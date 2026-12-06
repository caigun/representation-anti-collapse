#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
# Collapse diagnostics for one finished run (owner: P2).
#   RUN_DIR  run folder with config.yaml and encoder.pt
# Output: diagnostics.json in RUN_DIR, or in $HPC_RUN_DIR/team/baselines/<name>/ when
# RUN_DIR is a teammate's folder outside your own $HPC_RUN_DIR (mounted read-only).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
TEAM_GPU=1
: "${RUN_DIR:?Set RUN_DIR to a finished run folder.}"
source team/p1_pipeline/hpc_common.sh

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
run_python -m team.p2_diagnosis.diagnose "$RUN_DIR" --out "$out/diagnostics.json" ${TEAM_DIAG_ARGS:-}
