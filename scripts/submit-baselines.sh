#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 {all|prepare|smoke|full|final-test}"
}

stage=${1:-all}
case "$stage" in
    all|prepare|smoke|full|final-test) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/fall26/load-hpc.sh
unset FALL26_SOURCE_REVISION
source scripts/fall26/check-source.sh
umask 077
mkdir -p "$HPC_LOG_DIR"
python3 scripts/bootstrap-upstream.py

submit() {
    local partition=$1 script=$2
    shift 2
    sbatch --parsable --open-mode=append --export=ALL --account="$HPC_ACCOUNT" --partition="$partition" --chdir="$PWD" \
        --output="$HPC_LOG_DIR/slurm-%j.out" --error="$HPC_LOG_DIR/slurm-%j.err" "$@" "scripts/fall26/$script.sbatch"
}

if [[ "$stage" == prepare || "$stage" == all ]]; then
    data_job=$(submit "$HPC_CPU_PARTITION" data)
    printf 'Data job: %s\n' "$data_job"
    env_job=$(submit "$HPC_CPU_PARTITION" environment)
    printf 'Environment job: %s\n' "$env_job"
fi

case "$stage" in
    all)
        smoke_job=$(submit "$HPC_GPU_PARTITION" smoke --kill-on-invalid-dep=yes \
            "--dependency=afterok:${data_job%%;*}:${env_job%%;*}")
        printf 'Smoke job: %s\n' "$smoke_job"
        full_job=$(submit "$HPC_GPU_PARTITION" full --kill-on-invalid-dep=yes \
            "--dependency=afterok:${smoke_job%%;*}")
        printf 'Full training and validation array: %s\n' "$full_job"
        ;;
    smoke|full)
        submit "$HPC_GPU_PARTITION" "$stage"
        ;;
    final-test)
        export FALL26_MODE=final-test FALL26_CRITERION=all
        submit "$HPC_GPU_PARTITION" run --time=02:00:00
        ;;
esac
