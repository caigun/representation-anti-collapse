#!/usr/bin/env bash
# P1's jobs (setup and scoring). Run from the repository root on a login node.
#
#   team/p1_pipeline/submit_p1.sh smoke                       Day 1: 1-epoch check of train + export
#   team/p1_pipeline/submit_p1.sh baselines BASELINE_ROOT     Day 2: official score.py on the 3 baselines
#   team/p1_pipeline/submit_p1.sh reference                   Day 2: VICReg reference, 10 epochs
#   team/p1_pipeline/submit_p1.sh beta CLIP BETA QUEUE        Day 3: beta/10 and beta*10 for the winner, 10 epochs
#   team/p1_pipeline/submit_p1.sh test RUN_DIR [RUN_DIR...]   Day 6: test split, once, your own final runs
#
# BASELINE_ROOT is the folder holding vicreg/, sigreg/ and none/ (default $HPC_RUN_DIR/baseline).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source team/p1_pipeline/submit_lib.sh

stage=${1:-}
shift || true
case "$stage" in
    smoke)
        submit_train vicreg none 0 0 1 42 smoke
        ;;
    baselines)
        root=${1:-$HPC_RUN_DIR/baseline}
        for criterion in vicreg sigreg none; do
            submit_score "$root/$criterion/seed-42"
        done
        ;;
    reference)
        submit_train vicreg none 0 0 10 42
        ;;
    beta)
        clip=${1:?clip} beta=${2:?beta} queue=${3:?queue}
        submit_train vicreg "$clip" "$(div10 "$beta")" "$queue" 10 42
        submit_train vicreg "$clip" "$(times10 "$beta")" "$queue" 10 42
        ;;
    test)
        [[ $# -ge 1 ]] || { echo "Give the final run folders." >&2; exit 2; }
        submit_test "$@"
        ;;
    *)
        sed -n '2,11p' "$0"
        exit 2
        ;;
esac
