#!/usr/bin/env bash
# Submit the four Whiten runs in configs/whiten_beta_ablation.tsv with automatic partition routing.
# Pass a run name such as whiten-b1-q512-e10-s42 to submit only that run.
# Set HPC_CONFIG to a private cluster configuration with a dedicated HPC_RUN_DIR and HPC_LOG_DIR.

set -euo pipefail
umask 077
requested_run=${1:-}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/fall26/load-hpc.sh
source scripts/fall26/check-source.sh
python3 scripts/bootstrap-upstream.py --check
: "${HPC_GPU_CONSTRAINT:?Set HPC_GPU_CONSTRAINT in the local cluster configuration.}"
export HPC_TEAM_RUNTIME HPC_GPU_PRIORITY_PARTITION

mkdir -p "$HPC_LOG_DIR"
jobs="$HPC_LOG_DIR/whiten-beta-ablation-jobs.tsv"
exec 9>"$jobs.lock"
flock -n 9
touch "$jobs"

matched=false
while IFS=$'\t' read -r base clip beta queue eps min_rows epochs seed; do
    run="$clip-b$beta-q$queue-e$epochs-s$seed"
    if [[ -n "$requested_run" && "$run" != "$requested_run" ]]; then
        continue
    fi
    matched=true
    if cut -f 1 "$jobs" | grep -Fxq "$run"; then
        continue
    fi
    case "$epochs" in
        10) time_limit=04:00:00 ;;
        30) time_limit=10:00:00 ;;
        *) printf 'Unexpected epoch count for %s: %s\n' "$run" "$epochs" >&2; exit 2 ;;
    esac

    job=$(BASE="$base" CLIP="$clip" BETA="$beta" QUEUE="$queue" EPOCHS="$epochs" SEED="$seed" MODE=full \
        TEAM_ARGS="--whiten-eps $eps --min-rows $min_rows" TEAM_EXPORT_ARGS= \
        sbatch --parsable --account="$HPC_ACCOUNT" --constraint="$HPC_GPU_CONSTRAINT" \
        --open-mode=append --export=ALL --job-name="$run" --time="$time_limit" \
        --output="$HPC_LOG_DIR/slurm-%j.out" --error="$HPC_LOG_DIR/slurm-%j.err" \
        team/p1_pipeline/train_clip.sbatch)
    printf '%s\t%s\n' "$run" "${job%%;*}" | tee -a "$jobs"
done < <(tail -n +2 configs/whiten_beta_ablation.tsv)

if [[ "$matched" == false ]]; then
    printf 'No configured run matches %s.\n' "$requested_run" >&2
    exit 2
fi
