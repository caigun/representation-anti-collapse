# Helpers for the per-person submit scripts (owner: P1).
# Source from the repository root on a login node:  source team/p1_pipeline/submit_lib.sh
# Same checks as scripts/submit-baselines.sh: your hpc.env, a clean committed checkout,
# the pinned upstream code. Jobs then refuse to run if the checkout changes under them.

set -euo pipefail
source scripts/fall26/load-hpc.sh
unset FALL26_SOURCE_REVISION
source scripts/fall26/check-source.sh
umask 077
mkdir -p "$HPC_LOG_DIR"
python3 scripts/bootstrap-upstream.py

team_sbatch() {  # team_sbatch PARTITION SCRIPT EXPORTS [extra sbatch options...]
    local partition=$1 script=$2 exports=$3
    shift 3
    sbatch --parsable --open-mode=append --export="ALL,$exports" --account="$HPC_ACCOUNT" \
        --partition="$partition" --chdir="$PWD" \
        --output="$HPC_LOG_DIR/slurm-%j.out" --error="$HPC_LOG_DIR/slurm-%j.err" "$@" "$script"
}

# submit_train BASE CLIP BETA QUEUE EPOCHS SEED [MODE]   (MODE = full | smoke)
submit_train() {
    local base=$1 clip=$2 beta=$3 queue=$4 epochs=$5 seed=$6 mode=${7:-full} job time=16:00:00
    [[ "$mode" == smoke ]] && time=00:30:00
    job=$(team_sbatch "$HPC_GPU_PARTITION" team/p1_pipeline/train_clip.sbatch \
        "BASE=$base,CLIP=$clip,BETA=$beta,QUEUE=$queue,EPOCHS=$epochs,SEED=$seed,MODE=$mode" \
        --job-name="$clip-b$beta-e$epochs-s$seed" --time="$time")
    printf 'job %-10s train  base=%s clip=%s beta=%s queue=%s epochs=%s seed=%s (%s)\n' \
        "$job" "$base" "$clip" "$beta" "$queue" "$epochs" "$seed" "$mode"
}

# submit_score RUN_DIR      export + score an existing run (no training)
submit_score() {
    local job
    job=$(team_sbatch "$HPC_GPU_PARTITION" team/p1_pipeline/score_run.sbatch "RUN_DIR=$1" --job-name=score)
    printf 'job %-10s score  %s\n' "$job" "$1"
}

# submit_diagnose RUN_DIR   P2's diagnostics on one run
submit_diagnose() {
    local job
    job=$(team_sbatch "$HPC_GPU_PARTITION" team/p2_diagnosis/diagnose.sbatch "RUN_DIR=$1" --job-name=diagnose)
    printf 'job %-10s diagnose  %s\n' "$job" "$1"
}

# submit_test RUN_DIR...    test split, once, final models only
submit_test() {
    local job
    job=$(team_sbatch "$HPC_CPU_PARTITION" team/p1_pipeline/final_test.sbatch "RUN_DIRS=$*" --job-name=final-test)
    printf 'job %-10s final test  %s\n' "$job" "$*"
}

# times10 / div10: the two extra beta values for the beta ablation
times10() { python3 -c "import sys; print(f'{float(sys.argv[1]) * 10:g}')" "$1"; }
div10() { python3 -c "import sys; print(f'{float(sys.argv[1]) / 10:g}')" "$1"; }
