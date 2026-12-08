#!/bin/bash
#SBATCH -J vb_walkthrough
#SBATCH -p cpu1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o /mnt/lustre/home/claassen/clami464/main/storage/vesselbayes/walkthrough/logs/%x_%j.log
# Run the whole walkthrough headless (papermill) on a compute node.
#   sbatch scripts/run_notebook.sbatch [patient]      default um09
# Writes notebooks/walkthrough_<patient>.ipynb with all outputs. Fits are cached, so a rerun only redraws.
set -eo pipefail
P=${1:-um09}
ROOT=/mnt/lustre/home/claassen/clami464/main/deploy/vesselbayes
ENV=/mnt/lustre/home/claassen/clami464/main/storage/envs/a3
export PATH=$ENV/bin:$PATH PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $ROOT/notebooks
echo "patient $P on $(hostname) at $(date)"
papermill walkthrough.ipynb walkthrough_$P.ipynb -p PATIENT $P -k python3 --log-output
echo "done $(date)"
