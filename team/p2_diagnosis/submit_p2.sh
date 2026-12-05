#!/usr/bin/env bash
# P2's jobs (diagnosis, winner seed 44, results table).
# Run from the repository root on a login node. Needs team/p1_pipeline committed.
#
#   team/p2_diagnosis/submit_p2.sh baselines BASELINE_ROOT     Day 2: diagnostics on the 3 baselines
#   team/p2_diagnosis/submit_p2.sh diagnose RUN_DIR [...]      Day 4: diagnostics on any finished runs
#   team/p2_diagnosis/submit_p2.sh winner CLIP BETA QUEUE      Day 3: winner, full 30 epochs, seed 44
#   team/p2_diagnosis/submit_p2.sh collect [ROOT ...]          Day 3-5: results.csv from your own runs
#
# BASELINE_ROOT is the folder holding vicreg/, sigreg/ and none/ (default $HPC_RUN_DIR/baseline).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source team/p1_pipeline/submit_lib.sh

stage=${1:-}
shift || true
case "$stage" in
    baselines)
        root=${1:-$HPC_RUN_DIR/baseline}
        for criterion in vicreg sigreg none; do
            submit_diagnose "$root/$criterion/seed-42"
        done
        ;;
    diagnose)
        [[ $# -ge 1 ]] || { echo "Give run folders." >&2; exit 2; }
        for run in "$@"; do submit_diagnose "$run"; done
        ;;
    winner)
        submit_train vicreg "${1:?clip}" "${2:?beta}" "${3:?queue}" 30 44
        ;;
    collect)
        roots=${*:-$HPC_RUN_DIR/team $HPC_RUN_DIR/baseline}
        job=$(team_sbatch "$HPC_CPU_PARTITION" team/p2_diagnosis/collect.sbatch "ROOTS=$roots" --job-name=collect)
        printf 'job %-10s collect  %s -> %s/team/results.csv\n' "$job" "$roots" "$HPC_RUN_DIR"
        ;;
    *)
        sed -n '2,10p' "$0"
        exit 2
        ;;
esac
