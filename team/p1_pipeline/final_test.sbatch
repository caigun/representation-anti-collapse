#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# Score the reserved test split ONCE, for final models only (Day 6). Each person runs it
# on their own final runs (P1: the 3 re-scored baselines; P2, P3, P4: their winner run).
#   RUN_DIRS  space-separated run folders that already have embeddings.npz and score-val.json
# Output per run: score-test.json and score-test.txt (with the receipt lines for the submission).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
: "${RUN_DIRS:?Set RUN_DIRS to the final run folders.}"
source team/p1_pipeline/hpc_common.sh

for run in $RUN_DIRS; do
    if [[ ! -f "$run/score-val.json" ]]; then
        echo "Skip $run: no score-val.json, so it is not a scored final model." >&2
        continue
    fi
    if [[ -f "$run/score-test.json" ]]; then
        echo "Skip $run: test already scored once." >&2
        continue
    fi
    run_python -m team.p1_pipeline.score_json "$run/embeddings.npz" --test
done
