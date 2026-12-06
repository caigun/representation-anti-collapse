# Shared start of every team Slurm job (owner: P1). Source from the repository root
# inside a job. Mirrors scripts/fall26/run.sbatch: same hpc.env, same container,
# same environment and dataset checks, same source-revision check.
#
# Set TEAM_GPU=1 before sourcing for GPU jobs (adds --nv to the container).
# Set TEAM_EXTRA_BIND=/some/path before calling run_python to mount a run folder outside
# $HPC_RUN_DIR read-only (for example a teammate's baseline folder you can read).

source scripts/fall26/load-hpc.sh
source scripts/fall26/check-source.sh
python3 scripts/bootstrap-upstream.py --check
umask 077

export THE_WELL_DATA_DIR="$HPC_DATA_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
TEAM_RUN_ROOT="$HPC_RUN_DIR/team"
mkdir -p "$HPC_ENV_DIR/container-cache" "$TEAM_RUN_ROOT"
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
    local binds="$PWD:$PWD,$HPC_DATA_DIR:$HPC_DATA_DIR:ro,$HPC_RUN_DIR:$HPC_RUN_DIR"
    if [[ -n "${TEAM_EXTRA_BIND:-}" ]]; then binds="$binds,$TEAM_EXTRA_BIND:$TEAM_EXTRA_BIND:ro"; fi
    "$container" exec ${TEAM_GPU:+--nv} --bind "$binds" \
        --env "FALL26_SOURCE_REVISION=$FALL26_SOURCE_REVISION" \
        --overlay "$HPC_ENV_DIR/conda.ext3:ro" "$HPC_IMAGE" \
        "$HPC_CONDA_PREFIX/bin/python" -u "$@"
}

# Run folder name; must match team/p1_pipeline/train_clip.py run_name().
team_run_name() {
    local tail="e${EPOCHS}-s${SEED}"
    if [[ "$CLIP" == none ]]; then
        printf '%s-ref-%s\n' "$BASE" "$tail"
    elif [[ "$BASE" == vicreg ]]; then
        printf '%s-b%s-q%s-%s\n' "$CLIP" "$BETA" "$QUEUE" "$tail"
    else
        printf 'predonly+%s-b%s-q%s-%s\n' "$CLIP" "$BETA" "$QUEUE" "$tail"
    fi
}

printf 'Slurm job %s, source revision %s\n' "${SLURM_JOB_ID:-none}" "$FALL26_SOURCE_REVISION"
[[ -n "${TEAM_GPU:-}" ]] && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
