#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
source scripts/fall26/load-hpc.sh
source scripts/fall26/check-source.sh
python3 scripts/bootstrap-upstream.py --check
umask 077

mode=${FALL26_MODE:-full}
criterion=${FALL26_CRITERION:-all}
seed=${FALL26_SEED:-42}
case "$mode" in
    smoke|full|final-test) ;;
    *) printf 'Unknown FALL26_MODE: %s\n' "$mode" >&2; exit 2 ;;
esac
case "$criterion" in
    all) criteria=(vicreg sigreg none) ;;
    vicreg|sigreg|none) criteria=("$criterion") ;;
    *) printf 'Unknown FALL26_CRITERION: %s\n' "$criterion" >&2; exit 2 ;;
esac

export THE_WELL_DATA_DIR="$HPC_DATA_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
mkdir -p "$HPC_ENV_DIR/container-cache" "$HPC_RUN_DIR"
export SINGULARITY_CACHEDIR="$HPC_ENV_DIR/container-cache" SINGULARITY_TMPDIR=/tmp
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR" APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"
container=$(command -v apptainer || command -v singularity)

exec 8>>"$HPC_ENV_DIR/.build.lock"
flock -s 8
if [[ -f "$HPC_DATA_DIR/.download.lock" ]]; then
    exec 7<"$HPC_DATA_DIR/.download.lock"
    flock -s 7
fi
stamp="$HPC_DATA_DIR/active_matter/dataset-revision.txt"
revision=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["revision"])' \
    < scripts/fall26/active_matter_manifest.json)
if [[ ! -f "$stamp" || "$(cat "$stamp")" != "$revision" || ! -f "$HPC_ENV_DIR/READY" ]]; then
    echo "Dataset or environment is missing or out of date. Run scripts/submit-baselines.sh prepare first." >&2
    exit 1
fi

run_python() {
    "$container" exec --nv --bind "$PWD:$PWD,$HPC_DATA_DIR:$HPC_DATA_DIR:ro,$HPC_RUN_DIR:$HPC_RUN_DIR" \
        --env "FALL26_SOURCE_REVISION=$FALL26_SOURCE_REVISION" \
        --overlay "$HPC_ENV_DIR/conda.ext3:ro" "$HPC_IMAGE" \
        "$HPC_CONDA_PREFIX/bin/python" -u "$@"
}

printf 'Slurm job %s, mode %s, source revision %s\n' "$SLURM_JOB_ID" "$mode" "$FALL26_SOURCE_REVISION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
run_root="$HPC_RUN_DIR/baseline"
if [[ "$mode" == smoke ]]; then
    mkdir -p "$HPC_RUN_DIR/smoke"
    run_root=$(mktemp -d "$HPC_RUN_DIR/smoke/job-$SLURM_JOB_ID.XXXXXX")
fi
for baseline in "${criteria[@]}"; do
    directory="$run_root/$baseline/seed-$seed"
    mkdir -p "$directory"
    (
        flock -n 9 || { echo "A run is already active at $directory" >&2; exit 1; }
        if [[ "$mode" != final-test ]]; then
            train_options=(--criterion "$baseline" --seed "$seed" --output "$directory")
            if [[ "$mode" == smoke ]]; then
                train_options+=(--epochs 1 --max-batches 4 --checkpoint-every 1)
            fi
            run_python -m physics_jepa.train_fall26 "${train_options[@]}"
        fi
        eval_options=("$directory" --seed "$seed")
        case "$mode" in
            smoke) eval_options+=(--max-batches 4 --probe-epochs 8) ;;
            final-test) eval_options+=(--final-test) ;;
        esac
        run_python -m physics_jepa.evaluate_fall26 "${eval_options[@]}"
    ) 9>"$directory/.run.lock"
done
