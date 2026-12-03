#!/usr/bin/env bash
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the project checkout.}"
source scripts/fall26/load-hpc.sh
source scripts/fall26/check-source.sh
umask 077

miniforge_version=25.3.1-0
container=$(command -v apptainer || command -v singularity)
mkdir -p "$HPC_ENV_DIR/container-cache"
export SINGULARITY_CACHEDIR="$HPC_ENV_DIR/container-cache" SINGULARITY_TMPDIR=/tmp
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR" APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"
exec 8>>"$HPC_ENV_DIR/.build.lock"
flock 8
rm -f "$HPC_ENV_DIR/READY"

installer="$HPC_ENV_DIR/Miniforge3-${miniforge_version}.sh"
if [[ ! -s "$installer" ]]; then
    curl --fail --location --retry 3 --silent --show-error \
        "https://github.com/conda-forge/miniforge/releases/download/${miniforge_version}/Miniforge3-${miniforge_version}-Linux-x86_64.sh" \
        -o "$installer.tmp"
    mv "$installer.tmp" "$installer"
fi

overlay="$HPC_ENV_DIR/conda.ext3"
if [[ ! -f "$overlay" ]]; then
    gzip -dc "$HPC_OVERLAY_TEMPLATE" > "$overlay.tmp"
    mv "$overlay.tmp" "$overlay"
fi

"$container" exec --bind "$PWD:$PWD,$HPC_ENV_DIR:$HPC_ENV_DIR" \
    --overlay "$overlay:rw" "$HPC_IMAGE" bash -eu -c '
        installer=$1
        prefix=$2
        export PIP_CACHE_DIR=$3
        if [[ ! -f "$prefix/.baseline-installed" ]]; then
            bash "$installer" -b -u -p "$prefix"
            touch "$prefix/.baseline-installed"
        fi
        python="$prefix/bin/python"
        "$python" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
        "$python" -m pip install -r requirements.txt
        "$python" -m pip check
        "$python" -c "import torch; from physics_jepa.data import WellDatasetForJEPA; print(torch.__version__, torch.version.cuda)"
        "$python" -m pip freeze
    ' _ "$installer" "$HPC_CONDA_PREFIX" "$HPC_ENV_DIR/pip-cache" | tee "$HPC_ENV_DIR/environment.log"
touch "$HPC_ENV_DIR/READY"
