"""Plot style, mean-field theory, simulation helpers and schematic primitives for
figures.ipynb. Symbols follow the manuscript: J_EF (GATE), J_EE (W_EE_REC), J_EI (W_IE),
J_IE (W_EI), J_II (W_II), gamma = phi', G the layer gain, J_EF* the coupling with G = 1."""
import os, sys
import numpy as np, torch
from scipy.stats import norm
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from srcs.params import Params
from srcs.models import LIFLayer, FFNet, async_rate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk

FIGDIR = os.path.join(ROOT, "fig")

# --------------------------------------------------------------------------- style
C = {"blue": "#0072B2", "red": "#D55E00", "green": "#009E73", "orange": "#E69F00",
     "purple": "#CC79A7", "cyan": "#56B4E9", "gray": "#999999", "black": "#000000"}
C_E, C_INH = C["blue"], "#c0392b"
LAYER_CMAP, LAYER_RANGE = "Blues", (0.5, 1.0)     # layers light (input) to dark (deepest)
WIDTH = fk.WIDTH["double"]

def use_style():
    plt.rcParams.update({**fk.BASE_RC, **fk.TYPE, "axes.prop_cycle": plt.cycler(color=fk.CYCLE)})

def save(fig, name):
    """fig/<name>.png and fig/<name>.pdf."""
    return fk.save(fig, os.path.join(FIGDIR, name))

def boxcar(y, K=50):
    """Edge-corrected moving average."""
    kern = np.ones(K)
    return np.convolve(y, kern, "same") / np.convolve(np.ones(len(y)), kern, "same")

def epoch_axis(ax, n_ep, ticks, lin=25):
    """Epoch axis linear over the first `lin` epochs (left half), logarithmic after."""
    L = np.log(n_ep/lin)
    fwd = lambda x: np.where(np.asarray(x, float) <= lin, 0.5*np.asarray(x, float)/lin,
                             0.5 + 0.5*np.log(np.maximum(x, lin)/lin)/L)
    inv = lambda y: np.where(np.asarray(y, float) <= 0.5, 2*lin*np.asarray(y, float),
                             lin*np.exp(np.maximum(np.asarray(y, float) - 0.5, 0)*2*L))
    ax.set_xscale("function", functions=(fwd, inv)); ax.set_xlim(0, n_ep)
    ax.set_xticks(ticks); ax.minorticks_off()
    ax.axvline(lin, color="0.85", lw=0.6, zorder=0)

# -------------------------------------------------------------------------- params
P = Params()
J_EF, J_EE, J_EI, J_IE, J_II = P.GATE, P.W_EE_REC, P.W_IE, P.W_EI, P.W_II
K_FF = P.N_IN * P.P_CON                 # expected feedforward fan-in
R_OP = P.AR_RATE                        # nominal input rate (Hz)
# Frozen test: a 1000 ms stimulus, rates read from 200 ms after onset (the deepest layer
# needs ~200 ms to settle) to its end.
T_TEST = 1000
W0, W1 = P.T_PRE_EVAL + 200, P.T_PRE_EVAL + T_TEST

# -------------------------------------------------------------------------- theory
def delta(gE, gI, JEE=J_EE, JEI=J_EI, JIE=J_IE, JII=J_II):
    return (1 - gE*JEE)*(1 + gI*JII) + gE*gI*JEI*JIE

def gain(gE, gI, JEF=J_EF, JEE=J_EE, JEI=J_EI, JIE=J_IE, JII=J_II):
    return gE*JEF*(1 + gI*JII) / delta(gE, gI, JEE, JEI, JIE, JII)

def jef_star(gE, gI, JEE=J_EE, JEI=J_EI, JIE=J_IE, JII=J_II):
    """Coupling with G = 1; NaN where the layer has no stable fixed point."""
    D = delta(gE, gI, JEE, JEI, JIE, JII)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((D > 0) & ((gE*JEE - gI*JII) < 2.0), D/(gE*(1 + gI*JII)), np.nan)

def phi_theory(u_hz, N=1000, T=3000, vlo=-6.0):
    """Stationary rate (Hz) of the model neuron under constant drive u (Hz): the Markov
    chain v <- alpha v + u + N(0, NOISE^2), absorbed at threshold, reset to 0 and held for
    REFR steps, propagated on a grid of v to stationarity."""
    a, th, sg = 1. - 1./P.TAU_M, P.THR, P.NOISE
    u = float(u_hz)/1000.
    edges = np.linspace(vlo, th, N+1); v = 0.5*(edges[:-1] + edges[1:])
    m = a*v + u
    K = np.diff(norm.cdf((edges[None, :] - m[:, None])/sg), axis=1)
    esc = 1. - norm.cdf((th - m)/sg)
    i0 = int(np.searchsorted(edges, 0.) - 1)
    pv = np.zeros(N); pv[i0] = 1.; r = np.zeros(int(P.REFR))
    for _ in range(T):
        S = float(pv @ esc); pv = pv @ K
        pv[i0] += r[0]
        r = np.concatenate([r[1:], [S]])
    return S*1000.

class Phi:
    """phi tabulated on a grid of total drive (Hz) and interpolated. E and I neurons share it."""
    def __init__(self, u=None, phi=None):
        self.u = np.concatenate([np.linspace(-140., -10., 14), np.linspace(-5., 700., 76)]) if u is None else u
        self.phi = np.array([phi_theory(x) for x in self.u]) if phi is None else phi
    def __call__(self, u_hz):
        return np.interp(np.clip(u_hz, self.u[0], self.u[-1]), self.u, self.phi)
    def gamma(self, u_hz, du=8.):
        return float((self(u_hz + du) - self(u_hz - du))/(2*du))

def mf_layer(r_in, phi, gate=J_EF, w_ie=J_EI, w_ei=J_IE, iters=400, damp=0.25):
    """Mean-field steady state (r_E, r_I) of one E/I layer, by damped iteration."""
    rE, rI = r_in, 0.5*r_in
    for _ in range(iters):
        rE += damp*(phi(gate*r_in + J_EE*rE - w_ie*rI) - rE)
        rI += damp*(phi(w_ei*rE - J_II*rI) - rI)
    return rE, rI

def mf_cascade(r0, phi, **kw):
    r, out = r0, [r0]
    for _ in range(P.N_LAY):
        r, _ = mf_layer(r, phi, **kw); out.append(r)
    return np.array(out)

def mf_fixed_point(r_in, phi, lo=0.3, hi=8., n=60, **kw):
    """Coupling at which the mean-field layer reproduces its input, by bisection."""
    for _ in range(n):
        mid = 0.5*(lo + hi)
        if mf_layer(r_in, phi, gate=mid, **kw)[0] < r_in: lo = mid
        else: hi = mid
    return 0.5*(lo + hi)

# ---------------------------------------------------------------------- simulation
def _kw(gate=None, w_ie=None, w_ei=None, **over):
    kw = dict(tau_m=P.TAU_M, tau_syn=P.TAU_SYN, thr=P.THR, refr=P.REFR, p=P.P_CON,
              noise=P.NOISE, delay=P.DELAY, gate=J_EF if gate is None else gate,
              kappa=P.KAPPA, eta=P.ETA, tau_trace=P.TAU_TRACE,
              tau_pre_stdp=P.TAU_PRE_STDP, tau_post_stdp=P.TAU_POST_STDP,
              dApre=P.DAPRE, dApost_scale=P.DAPOST_SCALE,
              frac_i=P.FRAC_I, p_ei=P.P_EI, w_ei=J_IE if w_ei is None else w_ei,
              w_ie=J_EI if w_ie is None else w_ie, w_ii=P.W_II, tau_syn_i=P.TAU_SYN_I,
              p_rec=P.P_EI, w_rec=P.W_EE_REC)
    kw.update(over); return kw

def probe(J, rate_hz, n=400, T=1200, burn=300, seed=0):
    """n unconnected LIF neurons, N_IN Poisson afferents at rate_hz, total in-weight J."""
    l = LIFLayer(n, P.N_IN, tau_m=P.TAU_M, tau_syn=P.TAU_SYN, thr=P.THR, refr=P.REFR,
                 p=P.P_CON, noise=P.NOISE, delay=0, gate=J, seed=seed)
    g = torch.Generator().manual_seed(seed + 777); lam = rate_hz/1000.; c = 0.
    for t in range(T):
        s = l.step((torch.rand(P.N_IN, generator=g) < lam).float() if lam > 0 else torch.zeros(P.N_IN))
        if t >= burn: c += s.sum().item()
    return c/(n*(T - burn))*1000.

def make_layer(seed=1, **kw):
    """One E/I layer with the project couplings."""
    return LIFLayer(P.N_PER, P.N_IN, seed=seed, **_kw(**kw))

def run_layer(L, rate_hz, T=800, burn=300, seed=0):
    """Drive one layer with Poisson input; return (r_E, r_I) in Hz."""
    inp, _ = async_rate(L.n_in, T, rate_hz, dur=T, seed=seed); L.reset()
    ce = ci = 0.
    for t in range(T):
        s = L.step(inp[t])
        if t >= burn: ce += s.sum().item(); ci += L.s_inh.sum().item()
    return ce/(L.n*(T-burn))*1000., ci/(L.inh.n*(T-burn))*1000.

def gain_sim(L, d=0.15, seeds=(0, 1, 2, 3, 4)):
    """Measured gain: slope of r_out(r_in) of one layer around R_OP."""
    lo = np.mean([run_layer(L, R_OP*(1-d), seed=s)[0] for s in seeds])
    hi = np.mean([run_layer(L, R_OP*(1+d), seed=s)[0] for s in seeds])
    return (hi - lo)/(R_OP*2*d)

def make_net(n_lay=None, stdp=False, homeo="none", seed0=0, **kw):
    return FFNet([P.N_IN] + [P.N_PER]*(n_lay or P.N_LAY), stdp=stdp, homeo=homeo,
                 seed0=seed0, **_kw(**kw))

def _bg(inp):
    return (inp + (torch.rand_like(inp) < P.BG_RATE/1000.).float()).clamp_(max=1.)

def test_input(seed=99999, dur=T_TEST):
    """Frozen-test stimulus: T_PRE_EVAL ms of silence, the ramped structured stimulus for
    `dur` ms, T_POST_EVAL ms of silence."""
    inp, _ = async_rate(P.N_IN, dur + P.T_POST_EVAL, R_OP, dur=dur, seed=seed,
                        tau_env=P.AR_TAU_ENV, cv=P.AR_CV, c_shared=P.AR_C_SHARED, tau_ou=P.AR_TAU_OU)
    return torch.cat([torch.zeros(P.T_PRE_EVAL, P.N_IN), _bg(inp)], dim=0)

def stim_rates(res, w0=W0, w1=W1):
    """Rate of the input (row 0) and of every layer inside the read-out window (Hz)."""
    return np.array([s[w0:w1].mean().item()*1000. for s in res["spikes"]])

def run_test(net, seed=99999, n_seeds=5):
    """Frozen test. Returns the recorded run for `seed` and the layer rates averaged over
    n_seeds stimulus realizations."""
    runs = [net.run(test_input(s), record=True) for s in range(seed, seed + n_seeds)]
    return runs[0], np.mean([stim_rates(r) for r in runs], 0)

def train_net(net, n_ep, seed0=0):
    """Train on the continuous structured stimulus; record per-epoch rates of the input and
    every layer, and the mean total afferent weight of every layer."""
    hist, ou = {"rate": [], "w": []}, None
    for ep in range(n_ep):
        inp, ou = async_rate(P.N_IN, int(P.AR_DUR), R_OP, dur=int(P.AR_DUR), seed=seed0 + ep,
                             cv=P.AR_CV, c_shared=P.AR_C_SHARED, tau_ou=P.AR_TAU_OU, ou0=ou)
        hist["rate"].append(net.run(_bg(inp), learn=True)["rates"])
        hist["w"].append(net.w_global_stats())
    return {k: np.array(v) for k, v in hist.items()}

# ------------------------------------------------------------------ raster panels
def raster_panel(fig, rect, res, label, color, n_samp=12, n_samp_i=3, scale_bar=False,
                 bar_ms=200, ylabels=True, strip_frac=0.24, gap_in=0.06, title_fs=None):
    """Population-rate strip above a sampled raster. rect = (x, y, w, h) in inches from
    the top-left (figkit.ax_in). Layers stack bottom-to-top from the input, light to dark;
    inhibitory neurons in C_INH. Time is a scale bar."""
    x, y, w, h = rect
    hs = strip_frac*h
    a1 = fk.ax_in(fig, x, y, w, hs)
    a2 = fk.ax_in(fig, x, y + hs + gap_in, w, h - hs - gap_in)
    spks, spks_i = res["spikes"], res.get("spikes_i")
    T_ms = spks[0].shape[0]; t = np.arange(T_ms)
    xlo, xhi = max(0, P.T_PRE_EVAL - 50), min(T_ms, P.T_PRE_EVAL + T_TEST + 100)
    lcols = plt.get_cmap(LAYER_CMAP)(np.linspace(*LAYER_RANGE, len(spks)))
    traces = [boxcar(sp.float().numpy().mean(1)*1000.) for sp in spks]
    for i, yy in enumerate(traces): a1.plot(t, yy, color=lcols[i], lw=0.9)
    a1.set_xticks([])
    a1.set_ylim(0, 1.15*max(1., max(yy[xlo:xhi].max() for yy in traces)))
    a1.yaxis.set_major_locator(plt.MaxNLocator(2, steps=[1, 2, 5, 10]))
    if ylabels: a1.set_ylabel("Rate\n(Hz)", labelpad=2, linespacing=1.0)
    a1.set_title(label, color=color, loc="left", pad=3, fontsize=title_fs or fk.TYPE["axes.labelsize"])
    rng = np.random.RandomState(0)
    yo, ypos, grid = 0, [], [0]
    for i, sp in enumerate(spks):
        groups = [(sp, lcols[i], n_samp)]
        if spks_i is not None and i > 0: groups.append((spks_i[i-1], C_INH, n_samp_i))
        y0 = yo
        for arr, col, n_k in groups:
            ts, ns = np.where(arr.numpy() > 0); uids = np.unique(ns)
            samp = np.sort(rng.choice(uids, min(n_k, len(uids)), replace=False)) if len(uids) else uids
            m = np.isin(ns, samp)
            if m.any():
                ym = {nid: yo + j for j, nid in enumerate(samp)}
                a2.scatter(ts[m], [ym[n] for n in ns[m]], c=[col]*m.sum(), s=1.2,
                           alpha=0.9, rasterized=True, linewidths=0)
            yo += n_k
        ypos.append((y0 + yo)//2); grid.append(yo)
    for gl in grid: a2.axhline(gl, color="0.85", lw=0.3, zorder=0)
    a2.set_yticks(ypos[::2]); a2.set_yticklabels((["in"] + [str(i) for i in range(1, len(spks))])[::2])
    a2.set_ylim(0, yo)
    if ylabels: a2.set_ylabel("Layer", labelpad=2)
    a2.set_xticks([]); a2.spines["bottom"].set_visible(False)
    for a in (a1, a2):
        a.set_xlim(xlo, xhi); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    if scale_bar:
        x0 = xlo + 15
        a2.plot([x0, x0 + bar_ms], [-0.05*yo]*2, color="k", lw=1.6, solid_capstyle="butt", clip_on=False)
        a2.text(x0 + bar_ms/2, -0.09*yo, f"{bar_ms} ms", ha="center", va="top", fontsize=fk.NOTE_FS)
    return a1, a2

# --------------------------------------------------------------------- schematics
# Drawn in the axes' own data units with equal aspect, so a schematic keeps its proportions.
def sch_axes(ax, w, h):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.set_axis_off()
    return ax

def sch_tri(ax, xy, s=1., color=C_E, label="E", fs=7.5, lc="w", z=3):
    """Excitatory population: a filled triangle."""
    x, y = xy
    ax.add_patch(plt.Polygon([[x - s, y - .72*s], [x + s, y - .72*s], [x, y + .95*s]],
                             closed=True, fc=color, ec="none", zorder=z))
    if label: ax.text(x, y - .28*s, label, ha="center", va="center", color=lc, fontsize=fs, zorder=z + 1)

def sch_arrow(ax, p0, p1, color="k", lw=1.1, head=7., z=2):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0., shrinkB=0.,
                                mutation_scale=head))

def sch_text(ax, xy, s, color="k", fs=6.5, ha="center", va="center", z=5):
    return ax.text(xy[0], xy[1], s, color=color, fontsize=fs, ha=ha, va=va, zorder=z)

def sch_pop(ax, xy, w=.55, h=1.5, n=7, color="0.45", z=3):
    """An afferent population: a column of dots."""
    ys = np.linspace(xy[1] - h/2, xy[1] + h/2, n)
    ax.scatter([xy[0]]*n, ys, s=w*22, c=color, linewidths=0, zorder=z)
