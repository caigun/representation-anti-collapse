# Source from the repository root.
current_revision=$(git rev-parse --verify HEAD)
checkout_status=$(git status --porcelain)
if [[ -n "$checkout_status" ]]; then
    echo "Commit the source tree before submitting or running a job." >&2
    exit 2
fi
if [[ -n "${FALL26_SOURCE_REVISION:-}" && "$FALL26_SOURCE_REVISION" != "$current_revision" ]]; then
    echo "The checkout revision differs from the submitted revision." >&2
    exit 2
fi
export FALL26_SOURCE_REVISION="$current_revision"
