# Source from the repository root.
HPC_CONFIG=${HPC_CONFIG:-"$PWD/hpc.env"}
if [[ ! -r "$HPC_CONFIG" ]]; then
    printf 'Missing HPC configuration: %s\nCopy hpc.env.example to hpc.env and edit it.\n' "$HPC_CONFIG" >&2
    exit 2
fi
HPC_CONFIG="$(cd "$(dirname "$HPC_CONFIG")" && pwd)/$(basename "$HPC_CONFIG")"
export HPC_CONFIG
source "$HPC_CONFIG"
if [[ -z "${HPC_ACCOUNT:-}" || "$HPC_ACCOUNT" == your-slurm-account ]]; then
    printf 'Set HPC_ACCOUNT in %s.\n' "$HPC_CONFIG" >&2
    exit 2
fi
