#!/bin/bash
#SBATCH --job-name=nb
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

# Execute figures.ipynb in place. With the caches present it only reads and redraws;
# run_all.sh submits it after the sims arrays.
#
# Submit from notebooks/ with the Python environment active (mkdir -p logs first).
# Set JUPYTER to use another executable. Change --partition to one your cluster has.

cd "$SLURM_SUBMIT_DIR" || exit 1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MPLBACKEND=Agg
NB=figures.ipynb
echo "Job=$SLURM_JOB_ID Node=$HOSTNAME  $NB  $(date)"
"${JUPYTER:-jupyter}" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=7200 "$NB"
echo "exit=$?  $(date)"
