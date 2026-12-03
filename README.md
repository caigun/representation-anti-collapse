# Representation Anti-Collapse Baselines

This repository reproduces three Active Matter runs with the same convolutional
JEPA encoder and predictor. Each run minimizes the latent prediction mean
squared error. VICReg adds variance and covariance penalties, SIGReg adds a
projected characteristic-function penalty, and the prediction-only control
uses the prediction loss alone.

| Run | Criterion | Regularization settings |
| --- | --- | --- |
| VICReg | `vicreg` | Standard deviation weight 40, covariance weight 2 |
| SIGReg | `sigreg` | SIGReg weight 1, 1,024 random projections |
| Prediction only | `none` | Prediction loss only |

All three use prediction weight 2, seed 42, 30 epochs, and 224 × 224 inputs.
Each sample has four context frames and four target frames. Training uses
AdamW, a batch size of 8, 32 gradient accumulation steps per full update, and
BF16 autocast. The
[baseline config](configs/train_activematter_fall26.yaml) records the settings
shared by training and evaluation.

## Reproduce on Slurm

Run these commands on a cluster login node in a checkout accessible to compute
nodes. The job definitions use Linux x86-64, Slurm, Apptainer or Singularity,
and a CUDA GPU with BF16 support. Git, Python 3.8 or newer, curl, gzip, and flock are
needed on the cluster. Allow 52 GiB for the dataset plus room for the container
overlay, package caches, and run outputs.

```bash
git clone https://github.com/caigun/representation-anti-collapse.git
cd representation-anti-collapse
cp hpc.env.example hpc.env
```

Set `HPC_ACCOUNT` in `hpc.env` to your Slurm allocation. The example uses the
shared NYU Burst queues and container files. Adjust the mount paths and
partitions for your cluster in the same file. `HPC_USER` defaults to the
current login, and `HPC_SCRATCH_ROOT` controls the default paths for data,
the environment, outputs, and Slurm logs. Git ignores `hpc.env`. To use
a configuration stored outside the checkout, pass its absolute path as
`HPC_CONFIG`. Keep the configuration readable by the compute nodes.

```bash
./scripts/submit-baselines.sh all
```

The launcher fetches and verifies the pinned, unmodified upstream checkout and
submits the dataset and environment preparation jobs. The smoke job runs short
training and validation for all three criteria in a fresh directory after
both prerequisites succeed. A three-task GPU array
then trains and validates the full baselines, one criterion at a time. The
container installs PyTorch 2.8.0 and torchvision 0.23.0 from the CUDA 12.8 wheel
index and records the resolved dependencies in
`$HPC_ENV_DIR/environment.log`. The data preparation job checks each shard
against the [dataset manifest](scripts/fall26/active_matter_manifest.json).

Replace `JOB_ID` with a job ID printed by the launcher to check status. Individual stages can
also be submitted after their prerequisites have completed.

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
./scripts/submit-baselines.sh prepare
./scripts/submit-baselines.sh smoke
./scripts/submit-baselines.sh full
```

Submit from a clean, committed checkout. Jobs verify that the checkout still
matches the submitted revision. The `full` stage resumes `last.pt` when the
source revision and training configuration match. Use a new `HPC_RUN_DIR` for
an older checkpoint without a revision or a run from a different revision.
Leave the checkout and its local configuration in place while jobs are queued
or running.
Each full run writes to `$HPC_RUN_DIR/baseline/<criterion>/seed-42/`. Smoke
runs write to `$HPC_RUN_DIR/smoke/job-<job-id>.<suffix>/`. Slurm appends
stdout and stderr to files in `$HPC_LOG_DIR`.

## Read the results

The evaluator freezes the trained encoder, fits a linear probe and a 5-nearest-
neighbors regressor on training embeddings, and reports MSE on held-out
validation embeddings for `alpha` and `zeta`. The main MSE averages the two
parameters after standardizing them with training statistics. The report also
includes per-parameter errors and embedding collapse diagnostics.

| File | Contents |
| --- | --- |
| `config.yaml` | Resolved run configuration |
| `training.jsonl` | Batch and epoch losses and training progress |
| `last.pt` | Resumable model and optimizer checkpoint with source revision |
| `encoder.pt` | Final encoder weights |
| `linear-probe.pt` | Fitted linear probe weights |
| `evaluation-valid.json` | Validation scores and collapse diagnostics |

Use validation results to compare methods. After the full validation runs and
once the evaluation protocol is fixed, run
`./scripts/submit-baselines.sh final-test` to write `evaluation-test.json`
for each baseline with the same protocol.

## Start an experiment

Create a branch from `main` before editing or running a new method. For example,
to try a different regularizer:

```bash
git switch main
git pull --ff-only
git switch -c experiment/alternate-regularizer
```

Commit the configuration and code used for the run, and set `HPC_RUN_DIR` to
an experiment-specific directory in your local HPC configuration. If another
branch has an active Slurm job, create a separate checkout with
`git worktree add -b experiment/<method> ../<experiment-checkout> main` so
that the job's working tree stays intact. See [AGENTS.md](AGENTS.md) for the
repository workflow.

## Sources

- [Upstream physics representation learning code at the pinned revision](https://github.com/helenqu/physical-representation-learning/tree/bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db)
- [The Well Active Matter dataset](https://huggingface.co/datasets/polymathic-ai/active_matter)
- [VICReg paper](https://arxiv.org/abs/2105.04906)
- [LeJEPA and SIGReg paper](https://arxiv.org/abs/2511.08544)
