#!/usr/bin/env bash
# V1 Barlow Twins and V3 log-det jobs, plus the winner's extra seed and two ablations.
# Run from the repository root on a login node. Needs team/p1_pipeline and team/p3_core committed.
# Every run is 10 epochs: tryouts, ablations, and the winner seed-43 run.
#
#   team/p4_variants/submit_p4.sh smoke                        1-epoch check of barlow and logdet
#   team/p4_variants/submit_p4.sh screen                       V1 and V3 tryouts: 10 epochs, seed 42
#   team/p4_variants/submit_p4.sh winner CLIP BETA QUEUE       winner seed 43: 10 epochs
#   team/p4_variants/submit_p4.sh ablations CLIP BETA QUEUE    without VICReg, and without memory; 10 epochs, seed 42
#
# Tryout settings: beta 10, queue 512.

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
        submit_train vicreg "${1:?clip}" "${2:?beta}" "${3:?queue}" 10 43
        ;;
    ablations)
        clip=${1:?clip} beta=${2:?beta} queue=${3:?queue}
        submit_train none "$clip" "$beta" "$queue" 10 42   # without VICReg: clip term only
        submit_train vicreg "$clip" "$beta" 0 10 42        # without memory: only the 8 current clips
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 2
        ;;
esac
