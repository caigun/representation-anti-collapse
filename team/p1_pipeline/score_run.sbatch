#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
# Export and score an already trained run, with no training (owner: P1).
# Used for the 3 baselines, whose repo evaluator is not the official protocol.
#   RUN_DIR  the run folder, e.g. $HPC_RUN_DIR/baseline/vicreg/seed-42
# Output: RUN_DIR/embeddings.npz and RUN_DIR/score-val.json

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
TEAM_GPU=1
: "${RUN_DIR:?Set RUN_DIR to a finished run folder.}"
source team/p1_pipeline/hpc_common.sh
# A folder outside your own $HPC_RUN_DIR (for example the teammate's baseline folder, readable
# to you) is mounted read-only, and the results go to your own
# $HPC_RUN_DIR/team/baselines/<criterion>-<seed folder>/ with copies of its log and config.
out="$RUN_DIR"
case "$RUN_DIR" in
    "$HPC_RUN_DIR"/*) ;;
    *)
        TEAM_EXTRA_BIND="$RUN_DIR"
        out="$TEAM_RUN_ROOT/baselines/$(basename "$(dirname "$RUN_DIR")")-$(basename "$RUN_DIR")"
        mkdir -p "$out"
        cp "$RUN_DIR/training.jsonl" "$RUN_DIR/config.yaml" "$out/"
        ;;
esac

# shellcheck disable=SC2086
run_python -m team.p1_pipeline.export_npz "$RUN_DIR" --out "$out/embeddings.npz" ${TEAM_EXPORT_ARGS:-}
run_python -m team.p1_pipeline.score_json "$out/embeddings.npz"
echo "Scored $RUN_DIR -> $out/score-val.json"
