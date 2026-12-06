#!/usr/bin/env bash
# P4's jobs (V1 Barlow Twins and V3 log-det, winner seed 43, two ablations).
# Run from the repository root on a login node. Needs team/p1_pipeline and team/p3_core committed.
#
#   team/p4_variants/submit_p4.sh smoke                        Day 2: 1-epoch check of barlow and logdet
#   team/p4_variants/submit_p4.sh screen                       Day 2: V1 and V3, 10 epochs, seed 42
#   team/p4_variants/submit_p4.sh winner CLIP BETA QUEUE       Day 3: winner, full 30 epochs, seed 43
#   team/p4_variants/submit_p4.sh ablations CLIP BETA QUEUE    Day 3: R_clip only, and no queue; 10 epochs
#
# Screening settings: beta 10, queue 512 (the plan's defaults).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source team/p1_pipeline/submit_lib.sh

stage=${1:-}
shift || true
case "$stage" in
    smoke)
        submit_train vicreg barlow 10 512 1 42 smoke
        submit_train vicreg logdet 10 512 1 42 smoke
        ;;
    screen)
        submit_train vicreg barlow 10 512 10 42
        submit_train vicreg logdet 10 512 10 42
        ;;
    winner)
        submit_train vicreg "${1:?clip}" "${2:?beta}" "${3:?queue}" 30 43
        ;;
    ablations)
        clip=${1:?clip} beta=${2:?beta} queue=${3:?queue}
        submit_train none "$clip" "$beta" "$queue" 10 42   # R_clip only: no patch VICReg
        submit_train vicreg "$clip" "$beta" 0 10 42        # no queue: only the 8 current rows
        ;;
    *)
        sed -n '2,10p' "$0"
        exit 2
        ;;
esac
