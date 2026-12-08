# relational-homeostatic-scaling

PyTorch simulations and figures for relational homeostatic scaling in a ten-layer
feedforward stack of E/I leaky integrate-and-fire layers.

## Files

- `srcs/models.py` — input generator (`async_rate`), `LIFLayer` and `FFNet`, with relational
  and target-rate homeostatic scaling and pair STDP on the feedforward synapses.
- `srcs/params.py` — default parameters.
- `notebooks/figures.ipynb` — Figures 1–4.
- `notebooks/figlib.py` — plot style, mean-field theory and simulation helpers.
- `notebooks/figkit.py` — figure layout and style helpers (panel placement, letters, save).
- `notebooks/sims.py` — the simulations behind Figures 2–4, one task per network.
- `notebooks/sims.sbatch` — one `sims.py` task as a SLURM array element.
- `notebooks/notebook.sbatch` — executes `figures.ipynb` on a compute node.
- `notebooks/run_all.sh` — submits all simulations, then the notebook.
- `fig/figure1A.png`, `fig/figure2A.png` — the drawn panel-A sources. The notebook writes
  `fig/figure{1..4}.{pdf,png}` and the simulations cache to `fig/cache/`; neither is tracked.

## Dependencies

Python 3, `torch`, `numpy`, `scipy`, `matplotlib`, `jupyter`.

## Running

```bash
bash notebooks/run_all.sh                    # all simulations, then the figures
cd notebooks && python sims.py fig3 --list   # the tasks of one figure
cd notebooks && mkdir -p logs && sbatch --array=0-100 sims.sbatch fig3   # one figure's simulations
```

`run_all.sh` submits one `sims.py` array per figure (cached in `fig/cache/figure{2,3,4}/`;
cached tasks are skipped) and then executes `figures.ipynb`. Figure 1 simulates inside the
notebook and caches to `fig/cache/figure1.pkl`. With all caches present,
`cd notebooks && sbatch notebook.sbatch` alone redraws the figures.

Activate the Python environment before submitting: the SLURM jobs inherit it and call
`python` and `jupyter` from `PATH` (set `PYTHON` or `JUPYTER` to override). Job logs go to
`notebooks/logs/`. The scripts request the `day` partition; change `--partition` in
`sims.sbatch` and `notebook.sbatch` to one your cluster has.
