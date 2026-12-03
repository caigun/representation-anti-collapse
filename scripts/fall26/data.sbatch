#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
source scripts/fall26/load-hpc.sh
source scripts/fall26/check-source.sh
umask 077
mkdir -p "$HPC_DATA_DIR"
exec flock "$HPC_DATA_DIR/.download.lock" python3 -u scripts/fall26/download_data.py "$HPC_DATA_DIR/active_matter"
