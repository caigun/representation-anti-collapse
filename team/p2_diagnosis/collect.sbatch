#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
# Build the results table from finished runs (owner: P2). CPU only.
#   ROOTS  space-separated folders to search (default: your team runs and baselines)
# Output: $HPC_RUN_DIR/team/results.csv and results-summary.csv

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
source team/p1_pipeline/hpc_common.sh
# shellcheck disable=SC2086
run_python -m team.p2_diagnosis.collect_results ${ROOTS:-$TEAM_RUN_ROOT $HPC_RUN_DIR/baseline} \
    --out "$TEAM_RUN_ROOT/results.csv"
