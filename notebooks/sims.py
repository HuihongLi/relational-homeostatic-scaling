"""Simulations behind Figures 2-4, one SLURM array task per network. Each task writes
fig/cache/<figure>/<task>.pkl; figures.ipynb reads them with load() and runs missing ones.

    python sims.py fig3 --list     # task names, one per array index
    python sims.py fig3 7          # run task 7
"""
import os, sys, pickle, time
import numpy as np, torch

import figlib as F
from figlib import P

CACHE = os.path.join(F.FIGDIR, "cache")

# ---------------------------------------------------------------------------------
# Figure 2: relational vs target-rate scaling, ten-layer stack, repeated
# ---------------------------------------------------------------------------------
FIG2 = dict(
    INITS={"decay": 1.2, "amplify": 3.0},
    RULES={"relational": dict(homeo="relational"),
           # target well below the input, so the attenuation it imposes is visible
           "target": dict(homeo="target", target_rate=10.0)},
    N_EP=300, N_REP=5,                        # repeats: own network draw + own stimulus
    RASTER_REP=0,                             # rasters are kept for this repeat only
)

def _fig2_tasks():
    return [(r, k, rep) for r in FIG2["RULES"] for k in FIG2["INITS"]
            for rep in range(FIG2["N_REP"])]

def _fig2_name(task):
    return f"{task[0]}_{task[1]}_rep{task[2]}"

def _fig2_run(task):
    rule, init, rep = task
    net = F.make_net(gate=FIG2["INITS"][init], seed0=rep, sd_kappa=0., sd_tau_m=0.,   # homogeneous
                     **FIG2["RULES"][rule])
    pre_res, pre_r = F.run_test(net)                       # untrained
    h = F.train_net(net, FIG2["N_EP"], seed0=1000*rep)
    post_res, post_r = F.run_test(net)                     # same network, after training
    out = dict(rate=h["rate"], w=h["w"], pre_rates=pre_r, post_rates=post_r)
    if rep == FIG2["RASTER_REP"]:
        out.update(pre_res=_slim(pre_res), post_res=_slim(post_res))
    return out

# ---------------------------------------------------------------------------------
# Figure 3: heterogeneity in kappa and tau_m swept together, ten-layer stack
# ---------------------------------------------------------------------------------
FIG3 = dict(
    RULE=dict(homeo="relational"),
    W0=1.2,                                   # every run starts in the decaying regime
    N_EP=200, N_REP=5,                        # repeats: own network draw + own stimulus
    SIGMAS=[0.0, 0.1, 0.2, 0.3, 0.5],         # CV, applied to kappa and tau_m together
    FAMS=["uniform", "normal", "lognormal", "gamma"],
    DIST_PN="uniform", SIG_PN=0.1,            # per-neuron panels
)

def _fig3_tasks():
    t = [("sweep", d, s, rep) for d in FIG3["FAMS"] for s in FIG3["SIGMAS"]
         for rep in range(FIG3["N_REP"])]
    return t + [("perneuron", FIG3["DIST_PN"], FIG3["SIG_PN"], 0)]

def _fig3_name(task):
    kind, d, s, rep = task
    return f"{kind}_{d}_{s:g}_rep{rep}"

def _fig3_net(dist, sig, seed0):
    return F.make_net(gate=FIG3["W0"], sd_kappa=sig, sd_tau_m=sig,
                      het_dist=dist, seed0=seed0, **FIG3["RULE"])

def _fig3_run(task):
    kind, d, s, rep = task
    net = _fig3_net(d, s, rep)
    h = F.train_net(net, FIG3["N_EP"], seed0=1000*rep)
    out = dict(rate=h["rate"], w=h["w"])                  # (epoch, 11), (epoch, 10)
    if kind == "perneuron":
        res = net.run(F.test_input(), record=True)
        het = net.analyze_heterogeneity(res, pre_steps=P.T_PRE_EVAL, stim_dur=F.T_TEST)
        s0, s1 = P.T_PRE_EVAL, P.T_PRE_EVAL + F.T_TEST
        # each layer's own input in the frozen test: the mean rate of the layer below
        lay_r = [res["spikes"][i][s0:s1].float().mean().item()*1000.
                 for i in range(len(res["spikes"]))]
        out.update(HET=het, LAY_R=np.array(lay_r))
    return out

# ---------------------------------------------------------------------------------
# Figure 4: STDP in the full ten-layer stack, alone and under each homeostatic rule
# ---------------------------------------------------------------------------------
FIG4 = dict(
    W0=1.62, N_EP=600, N_REP=5,               # start at J_EF^* (sigma/V_th = 0.169)
    KERNELS={"depressing": P.DAPOST_SCALE, "potentiating": 0.90},   # dApost_scale
    HOMEO={"none": dict(homeo="none"), "relational": dict(homeo="relational"),
           "target": dict(homeo="target", target_rate=10.0)},
    RASTER_REP=0,                             # rasters are kept for this repeat only
)

def _fig4_tasks():
    return [(k, h, r) for k in FIG4["KERNELS"] for h in FIG4["HOMEO"]
            for r in range(FIG4["N_REP"])]

def _fig4_name(task):
    return f"{task[0]}_{task[1]}_rep{task[2]}"

def _slim(res):
    return {"spikes": res["spikes"], "spikes_i": res.get("spikes_i")}

def _fig4_run(task):
    kern, homeo, rep = task
    net = F.make_net(gate=FIG4["W0"], seed0=rep, sd_kappa=0., sd_tau_m=0.,   # homogeneous
                     stdp=True, dApost_scale=FIG4["KERNELS"][kern], **FIG4["HOMEO"][homeo])
    pre_res, pre_r = F.run_test(net)
    h = F.train_net(net, FIG4["N_EP"], seed0=1000*rep)
    post_res, post_r = F.run_test(net)
    # per-synapse weights of every layer (keyed 1..10), and the mean weight onto each
    # afferent of layer 1 relative to the pool mean (for the weight-rate covariance)
    w = {i + 1: l.w_stdp[l.mask > 0].numpy().astype(np.float32)
         for i, l in enumerate(net.layers)}
    l = net.layers[0]
    col = (l.w_stdp.sum(0)/l.mask.sum(0).clamp(min=1)).numpy()
    col = col/col[l.mask.sum(0).numpy() > 0].mean()
    out = dict(rate=h["rate"], w=h["w"], pre_rates=pre_r, post_rates=post_r, w_final=w, col=col)
    if rep == FIG4["RASTER_REP"]:
        out.update(pre_res=_slim(pre_res), post_res=_slim(post_res))
    return out

# ---------------------------------------------------------------------------------
FIGS = {"fig2": (_fig2_tasks, _fig2_name, _fig2_run),
        "fig3": (_fig3_tasks, _fig3_name, _fig3_run),
        "fig4": (_fig4_tasks, _fig4_name, _fig4_run)}

def _path(fig, name):
    return os.path.join(CACHE, fig.replace("fig", "figure"), name + ".pkl")

def run_task(fig, i, force=False):
    tasks, name, run = FIGS[fig]
    task = tasks()[i]; path = _path(fig, name(task))
    if os.path.exists(path) and not force:
        print(f"[{fig}] {name(task)}: cached"); return path
    torch.manual_seed(10_000*int(fig[3:]) + i)                    # membrane-noise stream
    t0 = time.time()
    out = run(task)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f: pickle.dump(out, f)
    os.replace(tmp, path)                          # never leave a half-written file
    print(f"[{fig}] {name(task)}: done in {time.time()-t0:.0f}s -> {path}", flush=True)
    return path

def load(fig, compute_missing=True):
    """Every task's result, keyed by its task tuple. Missing tasks are run inline."""
    tasks, name, _ = FIGS[fig]
    out = {}
    for i, task in enumerate(tasks()):
        path = _path(fig, name(task))
        if not os.path.exists(path):
            if not compute_missing: continue
            run_task(fig, i)
        with open(path, "rb") as f: out[task] = pickle.load(f)
    return out

if __name__ == "__main__":
    fig = sys.argv[1]
    if sys.argv[2] == "--list":
        for i, t in enumerate(FIGS[fig][0]()): print(i, FIGS[fig][1](t))
    else:
        run_task(fig, int(sys.argv[2]), force="--force" in sys.argv)
