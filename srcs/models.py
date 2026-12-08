"""Feedforward stack of current-based LIF layers with homeostatic scaling and pair STDP
on the feedforward E->E synapses, and a fixed local E/I circuit inside each layer."""
import math, torch, numpy as np


def async_rate(n, T, rate=10., dur=500, seed=42, cv=0., tau_env=0., c_shared=0.,
               tau_ou=50., ou0=None):
    """Inhomogeneous Poisson input, lambda_i(t) = rate * env(t) * g_i * (1 + c*xi(t)).

    g_i is lognormal with mean 1 and CV `cv`, drawn from a fixed seed so the rate profile
    is a property of the population. env(t) ramps on and off with `tau_env` (ms). xi(t) is
    one OU process (unit variance, `tau_ou`) shared by all inputs; `ou0` continues it from
    a previous call. Returns (spikes, last xi)."""
    gen = torch.Generator().manual_seed(seed)
    T = int(T); dur = max(0, min(int(dur), T))
    lam = torch.zeros(T, n)
    if dur == 0: return lam, ou0
    env = torch.ones(dur, 1)
    if tau_env > 0:
        t = torch.arange(dur, dtype=torch.float32)
        env = ((1. - torch.exp(-t / tau_env)) *
               (1. - torch.exp(-(dur - 1. - t) / tau_env))).unsqueeze(1)
    g = torch.ones(1, n)
    if cv > 0:
        sd = float(np.sqrt(np.log1p(cv**2)))
        g = torch.exp(sd * torch.randn(1, n, generator=torch.Generator().manual_seed(12345))
                      - sd**2 / 2.)
    mod = torch.ones(dur, 1); ou_last = None
    if c_shared > 0:
        a = float(np.exp(-1. / tau_ou)); sig = float(np.sqrt(1. - a**2))
        z = torch.randn(dur, generator=gen) * sig
        xi = torch.empty(dur); xi[0] = z[0] + (0. if ou0 is None else a * float(ou0))
        for k in range(1, dur): xi[k] = a * xi[k-1] + z[k]
        mod = (1. + c_shared * xi).unsqueeze(1); ou_last = float(xi[-1])
    lam[:dur] = (rate / 1000.) * env * g * mod
    return ((torch.rand(T, n, generator=gen) < lam.clamp_(min=0., max=1.)).float(), ou_last)


def _sample_het(mean, cv, n, dist, gen):
    sd = cv * mean
    if dist == "normal":   return mean + sd * torch.randn(n, generator=gen)
    if dist == "uniform":
        hw = sd * math.sqrt(3); return mean - hw + 2 * hw * torch.rand(n, generator=gen)
    if dist == "lognormal":
        s2 = math.log(1 + (sd/mean)**2); mu = math.log(mean) - s2/2
        return torch.exp(mu + math.sqrt(s2) * torch.randn(n, generator=gen))
    if dist == "gamma":   # numpy draws, seeded from gen so successive calls stay independent
        sub = int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item())
        return torch.from_numpy(np.random.RandomState(sub)
                                .gamma((mean/sd)**2, sd**2/mean, size=n).astype(np.float32))
    raise ValueError(f"Unknown dist: {dist}")


class LIFLayer:
    """n LIF neurons with plastic feedforward weights w_stdp (n x n_in). Optional fixed
    recurrence (w_rec, sign rec_sign) and a local inhibitory LIFLayer (frac_i * n cells)
    driven by this layer's spikes and inhibiting it through w_ie. Every coupling is a total
    in-weight per postsynaptic neuron, in units of the threshold."""
    def __init__(self, n, n_in, tau_m, tau_syn, thr, refr, p, noise, delay, gate=1.0,
                 kappa=1., eta=0., tau_trace=1000., target_rate=0.,
                 tau_pre_stdp=20., tau_post_stdp=20., dApre=1e-5, dApost_scale=1.1,
                 frac_i=0., p_ei=0.1, w_ei=1.0, w_ie=0.2, w_ii=0.5, tau_syn_i=10.,
                 p_rec=0., w_rec=0., rec_sign=1., sd_kappa=0., sd_tau_m=0.,
                 het_dist="uniform", seed=0):
        self.n, self.n_in, self.refr_steps, self.noise = n, n_in, refr, noise
        self.thr, self.eta, self.target_rate, self.delay = float(thr), eta, target_rate, int(delay)
        gh = torch.Generator().manual_seed(seed + 10000)
        self.kappa_vals = (_sample_het(kappa, sd_kappa, n, het_dist, gh).clamp(min=0.)
                           if sd_kappa > 0 else torch.full((n,), float(kappa)))
        self.tau_m_vals = (_sample_het(tau_m, sd_tau_m, n, het_dist, gh).clamp(min=1.)
                           if sd_tau_m > 0 else torch.full((n,), float(tau_m)))
        self.alpha = (1. - 1. / self.tau_m_vals).clamp(min=0.)
        self.alpha_s = math.exp(-1/tau_syn)
        self.alpha_trace = math.exp(-1/tau_trace)
        self._A_plus = dApre
        self._A_minus = -dApre * tau_pre_stdp / tau_post_stdp * dApost_scale
        self.alpha_pre_stdp, self.alpha_post_stdp = math.exp(-1/tau_pre_stdp), math.exp(-1/tau_post_stdp)
        gen = torch.Generator().manual_seed(seed)
        self.mask = (torch.rand(n, n_in, generator=gen) < p).float()
        # x @ _avg_t is the mean spike count over each neuron's own afferents, unweighted
        self._avg_t = (self.mask / self.mask.sum(1, keepdim=True).clamp(min=1.)).t().contiguous()
        self.w_stdp = (self.mask / (n_in * p)) * float(gate)
        self._sync_w()
        self.dbuf = torch.zeros(self.delay, n_in) if self.delay > 0 else None
        self.w_rec = None
        if w_rec > 0 and p_rec > 0:
            gr = torch.Generator().manual_seed(seed + 30000)
            m = (torch.rand(n, n, generator=gr) < p_rec).float(); m.fill_diagonal_(0.)
            self.w_rec = (m / (n * p_rec)) * float(w_rec)
            self.alpha_s_rec = math.exp(-1/(tau_syn if rec_sign > 0 else tau_syn_i))
            self._rec_in = (1 - self.alpha_s_rec) * float(rec_sign)
        n_i = int(round(frac_i * n))
        self.inh = None
        if n_i > 0:
            self.inh = LIFLayer(n_i, n, tau_m, tau_syn, thr, refr, p_ei, noise, delay=0,
                                gate=w_ei, kappa=kappa, tau_trace=tau_trace,
                                sd_kappa=sd_kappa, sd_tau_m=sd_tau_m, tau_syn_i=tau_syn_i,
                                p_rec=p_ei, w_rec=w_ii, rec_sign=-1.,
                                het_dist=het_dist, seed=seed + 5000)
            gi = torch.Generator().manual_seed(seed + 20000)
            self.w_ie_t = ((torch.rand(n, n_i, generator=gi) < p_ei).float()
                           / (n_i * p_ei) * float(w_ie)).t().contiguous()
            self.alpha_s_i = math.exp(-1/tau_syn_i)
        self.reset()

    def _sync_w(self):
        self.w_t = self.w_stdp.t().contiguous()
        self.w_rowsum = self.w_stdp.sum(1).clamp(min=1e-8)

    def reset(self, keep=False):
        """Clear the per-epoch accumulators (spike count, STDP increments). Unless `keep`,
        also return every dynamical variable to rest; training epochs keep them, so the
        stimulus stream runs on across epochs."""
        self.s_post, self.dw_stdp = torch.zeros(self.n), torch.zeros(self.n, self.n_in)
        if self.inh is not None: self.inh.reset(keep)
        if keep: return
        z = lambda k: torch.zeros(k)
        self.v, self.I, self.refr_c = z(self.n), z(self.n), z(self.n)
        self.trace_pre, self.trace_post, self.Apost, self.Apre = z(self.n), z(self.n), z(self.n), z(self.n_in)
        if self.dbuf is not None: self.dbuf.zero_(); self.di = 0
        if self.w_rec is not None: self.I_rec, self.s_rec = z(self.n), z(self.n)
        if self.inh is not None: self.I_inh, self.s_inh = z(self.n), z(self.inh.n)

    @torch.no_grad()
    def step(self, x, do_stdp=False):
        if self.dbuf is not None:
            d = self.dbuf[self.di].clone(); self.dbuf[self.di] = x; self.di = (self.di+1) % self.delay; x = d
        ref = (self.refr_c > 0).float(); self.refr_c.sub_(1).clamp_(min=0)
        self.I.mul_(self.alpha_s).add_(x @ self.w_t, alpha=1-self.alpha_s)
        self.v.mul_(self.alpha).add_(self.I)
        # local loops read the previous step's spikes (1 ms delay)
        if self.w_rec is not None:
            self.I_rec.mul_(self.alpha_s_rec).add_(self.w_rec.mv(self.s_rec), alpha=self._rec_in)
            self.v.add_(self.I_rec)
        if self.inh is not None:
            self.I_inh.mul_(self.alpha_s_i).add_(self.s_inh @ self.w_ie_t, alpha=1-self.alpha_s_i)
            self.v.sub_(self.I_inh)
        if self.noise: self.v.add_(torch.randn_like(self.v) * self.noise)
        self.v.mul_(1 - ref)
        sp = (self.v >= self.thr).float()
        self.v.mul_(1 - sp); self.refr_c.add_(self.refr_steps * sp)
        self.s_post.add_(sp)
        self.trace_pre.mul_(self.alpha_trace).add_(x @ self._avg_t)
        self.trace_post.mul_(self.alpha_trace).add_(sp)
        if do_stdp:
            self.Apre.mul_(self.alpha_pre_stdp); self.Apost.mul_(self.alpha_post_stdp)
            pi, qi = x.nonzero(as_tuple=True)[0], sp.nonzero(as_tuple=True)[0]
            if len(pi):
                self.Apre[pi] += 1.0
                self.dw_stdp[:, pi] += self._A_minus * self.Apost.unsqueeze(1)
            if len(qi):
                self.Apost[qi] += 1.0
                self.dw_stdp[qi, :] += self._A_plus * self.Apre.unsqueeze(0)
        if self.w_rec is not None: self.s_rec = sp
        if self.inh is not None: self.s_inh = self.inh.step(sp)
        return sp

    @property
    def w_global(self):
        """Total feedforward weight W_j onto each neuron."""
        return self.w_stdp.sum(1)

    @torch.no_grad()
    def learn(self, T_sec, homeo, stdp):
        """End-of-epoch update. STDP adds its increments; the homeostatic rule then sets each
        row's total from the pre-STDP total and rescales the row to it, so STDP only
        redistributes weight. relational: dW_j = eta (kappa_j rbar_pre,j - rbar_post,j);
        target: dW_j = eta (r_target - r_j)."""
        base = self.w_rowsum.clone() if stdp else self.w_stdp.sum(1)
        if stdp:
            self.w_stdp.add_(self.dw_stdp * self.mask).clamp_(min=0); self._sync_w()
        if homeo == "none": return
        if homeo == "relational":
            delta = self.eta * (self.kappa_vals * self.trace_pre - self.trace_post)
        else:
            delta = self.eta * (self.target_rate - self.s_post / T_sec)
        self.w_stdp.mul_(((base + delta).clamp(min=0) / self.w_rowsum).unsqueeze(1))
        self._sync_w()


class FFNet:
    def __init__(self, sizes, stdp=False, homeo="none", seed0=0, **kw):
        """seed0 offsets every layer's connectivity draw, for independent repeats."""
        self.stdp, self.homeo = stdp, homeo
        self.layers = [LIFLayer(sizes[i], sizes[i-1], seed=seed0*len(sizes) + i, **kw)
                       for i in range(1, len(sizes))]

    @torch.no_grad()
    def run(self, inp, learn=False, record=False):
        """One epoch (learn=True: continues the network state, then updates the weights) or
        a frozen test (learn=False: starts and ends at rest). Returns the mean rate of the
        input and of every layer (Hz), and the spike trains if `record`."""
        T, T_s = inp.shape[0], inp.shape[0] / 1000.
        do_stdp = learn and self.stdp
        for l in self.layers: l.reset(keep=learn)
        has_inh = self.layers[0].inh is not None
        spikes = [inp] + [torch.zeros(T, l.n) for l in self.layers] if record else None
        spikes_i = [torch.zeros(T, l.inh.n) for l in self.layers] if record and has_inh else None
        counts = [inp.sum(0)] + [torch.zeros(l.n) for l in self.layers]
        for t in range(T):
            x = inp[t]
            for i, l in enumerate(self.layers):
                x = l.step(x, do_stdp)
                counts[i+1].add_(x)
                if record:
                    spikes[i+1][t] = x
                    if has_inh: spikes_i[i][t] = l.s_inh
        if learn:
            for l in self.layers: l.learn(T_s, self.homeo, do_stdp)
        else:
            for l in self.layers: l.reset()
        return {"spikes": spikes, "spikes_i": spikes_i,
                "rates": [c.mean().item()/T_s for c in counts]}

    def w_global_stats(self): return [l.w_global.mean().item() for l in self.layers]

    def analyze_heterogeneity(self, result, pre_steps=0, stim_dur=500):
        s0 = pre_steps; s1 = min(pre_steps + stim_dur, result["spikes"][0].shape[0])
        return {i+1: {"stim_rates": result["spikes"][i+1][s0:s1].sum(0).numpy() / max(s1 - s0, 1) * 1000.,
                      "kappa": l.kappa_vals.numpy().copy(), "tau_m": l.tau_m_vals.numpy().copy(),
                      "w_global": l.w_global.numpy().copy()}
                for i, l in enumerate(self.layers)}
