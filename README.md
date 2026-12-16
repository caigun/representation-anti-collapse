# Spreading Clips Apart: Clip-Level Whitening for a JEPA on Active Matter

Team rm-rf (Nancy Hu, Harry Wang, Wynnian Yang, Yvonne Yu), CSCI-GA 2572 Deep Learning, Fall 2026.

A JEPA trained on The Well's `active_matter` can lower its prediction loss by collapsing
its representation. The baseline criteria (VICReg, SIGReg) act on patch codes, but the
probe reads the clip code, the mean of the 196 patch codes. We keep VICReg on patches and
add a W-MSE whitening term on the clip codes of each batch:

```
L = L_pred + R_VICReg(patches) + beta * || W(C_pred) - W(C_real) ||_F^2 / B
W(Z) = (Z - mean(Z)) (Cov(Z) + eps I)^(-1/2)
```

`C_pred` and `C_real` are the clip codes of the predicted and real next clips. Final
setting: `beta = 10`, no queue (only the 8 clips of the current batch), `eps = 1e-3`.

## Results (10 epochs, official `score.py`)

MSE on z-scored (alpha, zeta), lower is better. Ours: mean ± std over seeds 42, 43, 44.
Baselines: seed 42. Dead = channels of the clip code with std < 1e-3.

| Method | Test linear | Test kNN | Dead channels |
| --- | --- | --- | --- |
| No criterion | 0.327 | 0.329 | 100% |
| SIGReg | 0.389 | 0.362 | 100% |
| VICReg | 0.246 | 0.306 | 0% |
| **VICReg + clip whitening, queue 0** | **0.151 ± 0.004** | **0.197 ± 0.015** | 0% |

All model choices used the validation split; each final model was scored on test once.
Per-run scores and collapse diagnostics: `results/p2_diagnosis/p2_diagnostics_all_e10.csv`.
Leaderboard submission (seed 43): `results/submission/receipt_rm-rf.txt`.

## Repository layout

| Path | Contents |
| --- | --- |
| `physics_jepa/` | Trainer and evaluator on top of the pinned upstream code (`train_fall26.py`, `evaluate_fall26.py`, `fall26.py`) |
| `configs/` | Course configuration shared by every run; beta ablation grid |
| `scripts/` | Environment, data and baseline Slurm jobs; upstream bootstrap |
| `team/p1_pipeline/` | Team training entry (`train_clip.py`), export to `.npz`, course `score.py` (unmodified), scoring jobs |
| `team/p2_diagnosis/` | Collapse diagnostics (`diagnose.py`) and results table (`collect_results.py`) |
| `team/p3_core/` | Clip-level terms: pooling, queue, variance control, whitening (`clip_core.py`) and tests |
| `team/p4_variants/` | Barlow Twins and log-det clip terms and tests |
| `results/` | Diagnostics, results table, test scores, leaderboard receipt |

## Setup

On an NYU Burst login node (Slurm account `ds_ga_1008_002-2026fa`):

```bash
git clone https://github.com/caigun/representation-anti-collapse.git
cd representation-anti-collapse
cp hpc.env.example hpc.env      # set HPC_ACCOUNT
./scripts/submit-baselines.sh prepare
```

`prepare` fetches the pinned upstream code and submits the data and environment jobs.
Submit every job from a clean, committed checkout: jobs check that the checkout still
matches the submitted revision.

## Reproduce

Run from the repository root on a login node. Team runs are written to
`$HPC_RUN_DIR/team/<clip>-b<beta>-q<queue>-e<epochs>-s<seed>/`.

**Final model** (VICReg + whitening, beta 10, queue 0, 10 epochs, three seeds):

```bash
source team/p1_pipeline/submit_lib.sh
for seed in 42 43 44; do submit_train vicreg whiten 10 0 10 "$seed"; done
```

**Baselines** (VICReg, SIGReg, no criterion):

```bash
./scripts/submit-baselines.sh full
```

Every run in this repository, baselines and team runs, trains for 10 epochs
(`num_epochs: 10` in `configs/train_activematter_fall26.yaml`).

**Ablations** (seed 42, 10 epochs):

```bash
source team/p1_pipeline/submit_lib.sh
submit_train vicreg whiten 1   0 10 42      # beta
submit_train vicreg whiten 100 0 10 42
submit_train vicreg whiten 10 512  10 42    # queue
submit_train vicreg whiten 10 2048 10 42
submit_train none   whiten 10 0 10 42       # no patch VICReg
submit_train vicreg var    10 512 10 42     # other clip terms
submit_train vicreg barlow 10 512 10 42
submit_train vicreg logdet 10 512 10 42
```

**Scoring.** Each run exports its embeddings and gets a validation score. Test, once,
on final models only:

```bash
team/p1_pipeline/submit_p1.sh test RUN_DIR [RUN_DIR ...]
```

The course script can also be run directly on an exported file:

```bash
python team/p1_pipeline/score.py --test rm-rf.npz
```

**Collapse diagnostics and results table:**

```bash
team/p2_diagnosis/submit_p2.sh diagnose RUN_DIR [RUN_DIR ...]
team/p2_diagnosis/submit_p2.sh collect
```

`diagnose.py` writes `diagnostics.json` in each run folder: RankMe of the clip codes,
between-clip share of each channel's patch variance, a ridge probe of the window's start
frame, and per-channel std (dead below 1e-3). It does not use the alpha and zeta labels.

## Run folder contents

| File | Contents |
| --- | --- |
| `config.yaml` | Resolved run configuration |
| `run-summary.json` | Clip term, beta, queue, epochs, seed, GPU, training time, validation score |
| `training.jsonl` | Per-epoch losses (prediction, VICReg, clip term) |
| `last.pt` | Resumable checkpoint (not in git) |
| `encoder.pt` | Final encoder weights (not in git) |
| `embeddings.npz` | Frozen clip codes for train, val and test, in the format `score.py` reads |
| `score-val.json`, `score-test.json` | Official scores |
| `diagnostics.json` | Collapse diagnostics |

## Sources

- [Upstream physics representation learning code at the pinned revision](https://github.com/helenqu/physical-representation-learning/tree/bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db)
- [The Well Active Matter dataset](https://huggingface.co/datasets/polymathic-ai/active_matter)
- [VICReg](https://arxiv.org/abs/2105.04906), [W-MSE whitening](https://arxiv.org/abs/2007.06346), [LeJEPA and SIGReg](https://arxiv.org/abs/2511.08544), [RankMe](https://arxiv.org/abs/2210.02885)
