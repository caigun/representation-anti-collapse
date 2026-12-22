# Environment

## Software

| Component | Version |
| --- | --- |
| Container image | `cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif` (Apptainer/Singularity) |
| Conda | Miniforge3 25.3.1-0, installed in a writable overlay |
| PyTorch | 2.8.0 (CUDA 12.8 wheel) |
| torchvision | 0.23.0 |
| Other Python packages | Pinned in `requirements.txt` |

`scripts/fall26/environment.sbatch` builds this environment and writes the full
`pip freeze` output to `$HPC_ENV_DIR/environment.log`.

To install the same packages without the container:

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
pip install -r requirements.txt
```

## Code and data versions

| Item | Pinned version |
| --- | --- |
| Upstream code | `helenqu/physical-representation-learning` at `bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db` |
| Dataset | `polymathic-ai/active_matter` at `dc3e9135a75b4e5a0d979086219fc97fe668f7a3` (82 files, SHA-256 in `scripts/fall26/active_matter_manifest.json`) |
| Course `score.py` | Fingerprint `da90da7af110` |

## Cluster setup

Jobs run under Slurm. Copy `hpc.env.example` to `hpc.env` and set the account, paths
and partitions, then run:

```bash
./scripts/submit-baselines.sh prepare
```

Each training job requests 1 GPU, 8 CPU cores and 64 GB of RAM. The default GPU
partition is `c12m85-a100-1`. The GPU must support bfloat16.

Each run records its GPU, seed, settings and source commit in the first line of
`training.jsonl`, and its training time and peak GPU memory in the last line.
As a reference, one 10-epoch run (`whiten-b10-q512-e10-s44`) took 2.95 hours on an
NVIDIA A100-SXM4-40GB with a peak of 7.9 GB of GPU memory.

## Precision and determinism

- Training uses bfloat16 autocast. The whitening term is computed in float64.
- Seeds: 42, 43 and 44 for the final model, 42 for baselines and ablations. The seed
  is set for Python, NumPy and PyTorch, and it fixes the data order of every epoch.
- `torch.use_deterministic_algorithms(True, warn_only=True)`,
  `cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` are set. Operations
  without a deterministic version only warn, so small differences can remain between
  runs and between GPU types.
