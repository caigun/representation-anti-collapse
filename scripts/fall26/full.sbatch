#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --array=0-2%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
criteria=(vicreg sigreg none)
export FALL26_CRITERION="${criteria[$SLURM_ARRAY_TASK_ID]}"
export FALL26_MODE=full
exec bash scripts/fall26/run.sbatch
