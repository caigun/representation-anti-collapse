#!/usr/bin/env bash
# P3's jobs (control and V2 whitening, winner seed 42, queue-size ablation).
# Run from the repository root on a login node. Needs team/p1_pipeline committed.
#
#   team/p3_core/submit_p3.sh smoke                          Day 2: 1-epoch check of var and whiten
#   team/p3_core/submit_p3.sh screen                         Day 2: control and V2, 10 epochs, seed 42
#   team/p3_core/submit_p3.sh winner CLIP BETA QUEUE         Day 3: winner, full 30 epochs, seed 42
#   team/p3_core/submit_p3.sh queue CLIP BETA OTHER_QUEUE    Day 3: queue-size ablation, 10 epochs
#
# Screening settings: beta 10, queue 512 (the plan's defaults).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source team/p1_pipeline/submit_lib.sh

stage=${1:-}
shift || true
case "$stage" in
    smoke)
        # Whitening activates at 256 rows (32 micro-batches of 8).
        # Exercise the active term and a second optimizer update.
        export TEAM_ARGS="${TEAM_ARGS:-} --max-batches 64"
        submit_train vicreg var 10 512 1 42 smoke
        submit_train vicreg whiten 10 512 1 42 smoke
        ;;
    screen)
        submit_train vicreg var 10 512 10 42
        submit_train vicreg whiten 10 512 10 42
        ;;
    winner)
        submit_train vicreg "${1:?clip}" "${2:?beta}" "${3:?queue}" 30 42
        ;;
    queue)
        submit_train vicreg "${1:?clip}" "${2:?beta}" "${3:?other queue size, e.g. 2048}" 10 42
        ;;
    *)
        sed -n '2,10p' "$0"
        exit 2
        ;;
esac
