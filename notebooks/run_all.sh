#!/bin/bash
# Run every simulation behind the figures, then redraw them all.
#
#   bash notebooks/run_all.sh     (on a login node; it runs from its own folder)
#
# Submits one SLURM array per figure (sims.sbatch -> sims.py, one task per network,
# cached in fig/cache/figure{2,3,4}/<task>.pkl), then executes figures.ipynb once all
# arrays have finished (notebook.sbatch). Figure 1 simulates inside the notebook and
# caches to fig/cache/figure1.pkl.
#
# Everything is submitted from notebooks/, so the SLURM jobs run there too and log to
# notebooks/logs/. Activate the Python environment first; the jobs inherit it.
#
# A task whose .pkl exists is skipped, so after a partial failure rerunning this script
# only redoes what is missing. To rerun from scratch, move fig/cache/ aside first.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs                 # SLURM writes the job logs here

ids=()
for fig in fig2 fig3 fig4; do
    n=$(python sims.py "$fig" --list | tail -1 | awk '{print $1}')   # last task index
    id=$(sbatch --parsable --array=0-"$n" sims.sbatch "$fig")
    echo "$fig: array 0-$n -> job $id"
    ids+=("$id")
done
dep=$(IFS=:; echo "${ids[*]}")
nb=$(sbatch --parsable --dependency=afterok:"$dep" notebook.sbatch figures.ipynb)
echo "figures.ipynb -> job $nb (after $dep)"
