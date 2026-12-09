#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
# Train one team run, then export its codes and score them on val (owner: P1).
# Submitted by team/p1_pipeline/submit_lib.sh::submit_train with these variables:
#   BASE   vicreg | none          patch VICReg loss, or prediction only
#   CLIP   none | var | whiten | barlow | logdet
#   BETA   weight of the clip term          QUEUE  queue size (0 = no queue)
#   EPOCHS 30 for full runs, 10 for screening and ablations
#   SEED   42 for screening; 42, 43, 44 for the winner
#   MODE   full | smoke                     TEAM_ARGS  extra options for train_clip.py
#   TEAM_EXPORT_ARGS  extra options for export_npz.py (optional, e.g. --batch-size 16)
# Output: $HPC_RUN_DIR/team/<run name>/ with training.jsonl, encoder.pt,
#         embeddings.npz, score-val.json.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
TEAM_GPU=1
if [[ -n "${HPC_GPU_PRIORITY_PARTITION:-}" && "${SLURM_JOB_PARTITION:-}" != "$HPC_GPU_PRIORITY_PARTITION" ]]; then
    printf 'Expected partition %s; received %s.\n' "$HPC_GPU_PRIORITY_PARTITION" "${SLURM_JOB_PARTITION:-unknown}" >&2
    exit 2
fi
source "${HPC_TEAM_RUNTIME:-team/p1_pipeline/hpc_common.sh}"

BASE=${BASE:-vicreg} CLIP=${CLIP:-none} BETA=${BETA:-10} QUEUE=${QUEUE:-512}
EPOCHS=${EPOCHS:-30} SEED=${SEED:-42} MODE=${MODE:-full}
name=$(team_run_name)
if [[ "$MODE" == smoke ]]; then
    mkdir -p "$TEAM_RUN_ROOT/smoke"
    directory=$(mktemp -d "$TEAM_RUN_ROOT/smoke/job-$SLURM_JOB_ID.XXXXXX")/$name
else
    directory="$TEAM_RUN_ROOT/$name"
fi
mkdir -p "$directory"
echo "Run folder: $directory"

(
    flock -n 9 || { echo "A run is already active at $directory" >&2; exit 1; }
    options=(--base "$BASE" --clip "$CLIP" --beta "$BETA" --queue "$QUEUE" --seed "$SEED" --output "$directory")
    if [[ "$MODE" == smoke ]]; then
        options+=(--epochs 1 --max-batches 4 --checkpoint-every 1)
    else
        options+=(--epochs "$EPOCHS")
    fi
    # shellcheck disable=SC2086
    run_python -m team.p1_pipeline.train_clip "${options[@]}" ${TEAM_ARGS:-}
    if [[ "$MODE" == smoke ]]; then
        run_python -m team.p1_pipeline.export_npz "$directory" --max-batches 2 ${TEAM_EXPORT_ARGS:-}
        echo "Smoke run passed: $directory"
        exit 0
    fi
    run_python -m team.p1_pipeline.export_npz "$directory" ${TEAM_EXPORT_ARGS:-}
    run_python -m team.p1_pipeline.score_json "$directory/embeddings.npz"
) 9>"$directory/.run.lock"
