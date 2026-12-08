#!/bin/bash
#SBATCH --job-name=sims
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00

# One array task of sims.py -> fig/cache/<figure>/<task>.pkl
#
#   python sims.py fig3 --list                 # what each index runs
#   mkdir -p logs && sbatch --array=0-29 sims.sbatch fig4
#
# Submit from notebooks/ with the Python environment active; the job inherits it.
# Set PYTHON to use another interpreter. Change --partition to one your cluster has.

cd "$SLURM_SUBMIT_DIR" || exit 1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK \
       OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MPLBACKEND=Agg
echo "Job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} Node=$HOSTNAME  $(date)"
"${PYTHON:-python}" sims.py "$1" "$SLURM_ARRAY_TASK_ID"
echo "exit=$?  $(date)"
