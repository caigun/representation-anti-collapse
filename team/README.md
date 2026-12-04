# Team method: clip-level anti-collapse (branch `experiment/clip-level-reg`)

New loss = the VICReg baseline on patches + beta * R_clip, where R_clip looks at one
pooled code per clip, stacked with a queue of earlier clips. The repo's trainer
(`physics_jepa/train_fall26.py`) and the pinned upstream code are used unchanged.

| Folder | Owner | What is in it |
| --- | --- | --- |
| `team/p1_pipeline/` | P1 | `train_clip.py` (training entry), `export_npz.py`, `score_json.py` + the course `score.py` (unmodified), Slurm jobs, `submit_lib.sh`, `submit_p1.sh` |
| `team/p2_diagnosis/` | P2 | `diagnose.py`, `collect_results.py`, their Slurm jobs, `submit_p2.sh` |
| `team/p3_core/` | P3 | `clip_core.py` (pooling, queue, control `var`, V2 `whiten`, `ClipObjective`), `test_core.py`, `submit_p3.sh` |
| `team/p4_variants/` | P4 | `variants.py` (V1 `barlow`, V3 `logdet`), `test_variants.py`, `submit_p4.sh` |

`--clip` names: `none` (reference, no clip term), `var` (control), `whiten` (V2), `barlow` (V1), `logdet` (V3).

## Who waits for whom

We work in parallel: there is no fixed order. The flow chart is in the team plan doc
("Run order: who waits for whom"). A box can start as soon as every arrow into it is done.
Every command runs from the repository root, on a login node, in a clean committed checkout
of `experiment/clip-level-reg` with your own `hpc.env`. Words in capitals are values you fill in:
ROOT = the folder that holds `vicreg/`, `sigreg/` and `none/`; CLIP, BETA, QUEUE = the Day 3 choice;
DIRS = your own final run folders. Run folders land in `$HPC_RUN_DIR/team/<clip>-b<beta>-q<queue>-e<epochs>-s<seed>/`.

| Day | Box in the chart | Who | Waits for | What to type |
| --- | --- | --- | --- | --- |
| 1 | Add the pipeline code | P1 | nothing | copy `P1_pipeline/team` into the repo, commit, push (`HOW_TO_COMMIT.md`) |
| 1 | Smoke test | P1 | P1's code | `team/p1_pipeline/submit_p1.sh smoke` |
| 1 | Add diagnosis code | P2 | P1's code | copy `P2_diagnosis/team`, commit, push |
| 1 | Add loss code + quick CPU test | P3 | P1's code | copy `P3_core/team`, commit, push; `python -m team.p3_core.test_core` |
| 1 | Add V1 + V3 code + quick CPU test | P4 | P1's code | copy `P4_variants/team`, commit, push; `python -m team.p4_variants.test_variants` |
| 1-2 | Score baselines + VICReg 10-epoch run | P1 | smoke test | `submit_p1.sh baselines ROOT`, then `submit_p1.sh reference` |
| 1-2 | Collapse check on the 3 baselines | P2 | P2's code | `team/p2_diagnosis/submit_p2.sh baselines ROOT` |
| 1-2 | Short runs: control + V2 whitening | P3 | P3's code | `team/p3_core/submit_p3.sh smoke`, then `screen` |
| 1-2 | Short runs: V1 Barlow + V3 log-det | P4 | P4's code **and P3's code** (V1/V3 plug into `clip_core.py`) | `team/p4_variants/submit_p4.sh smoke`, then `screen` |
| 2 | Results table | everyone, then P2 | P1, P3 and P4 short runs | everyone: `submit_p2.sh collect`, send `results.csv` to P2; P2: `python -m team.p2_diagnosis.collect_results --merge p1.csv p2.csv p3.csv p4.csv --out all.csv` |
| 3 | Pick the winner | whole team | results table | meeting: choose CLIP, BETA, QUEUE |
| 3-5 | Ablation runs (beta/10, beta*10) | P1 | the meeting | `submit_p1.sh beta CLIP BETA QUEUE` |
| 3-5 | Winner run, seed 44 | P2 | the meeting | `submit_p2.sh winner CLIP BETA QUEUE` |
| 3-5 | Winner run, seed 42 + ablation queue 2048 | P3 | the meeting | `submit_p3.sh winner CLIP BETA QUEUE`, then `submit_p3.sh queue CLIP BETA 2048` |
| 3-5 | Winner run, seed 43 + 2 ablations | P4 | the meeting | `submit_p4.sh winner CLIP BETA QUEUE`, then `submit_p4.sh ablations CLIP BETA QUEUE` |
| 6 | Test score, once | each person | your own final runs | `team/p1_pipeline/submit_p1.sh test DIRS` (P1: the 3 baselines; P2, P3, P4: your winner run) |
| 6 | Final results table | P2 | everyone's test score | `submit_p2.sh diagnose DIRS` on the 3 winner runs, then collect and merge as on Day 2 |
| 7 | Write the report | whole team | final table | |

## Rules the code enforces, and ones it cannot

- Jobs refuse to start from an uncommitted checkout, and refuse to resume a run folder made by an
  older commit ("Checkpoint source revision differs"). After a code change, move the old folder away
  or rerun into a new one. Do not commit while your jobs are queued: use `git worktree`, as AGENTS.md says.
- A run preempted by Slurm is requeued and resumes from `last.pt`. The queue of pooled codes starts
  empty after a resume and refills within one optimizer update.
- `final_test.sbatch` refuses any folder without `score-val.json` and any folder already tested.
- Not enforced: compare only on val; change one thing at a time; keep the baselines' settings.

## Settings (defaults in `train_clip.py`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--base` | `vicreg` | `none` = prediction only (the R_clip-only ablation) |
| `--beta` | 10 | weight of the clip term |
| `--queue` | 512 | pooled codes kept from earlier micro-batches; 0 = no queue |
| `--min-rows` | var/barlow/logdet 32, whiten 256 | skip the clip term until this many rows |
| `--barlow-mu` | 0.005 | off-diagonal weight (Barlow Twins paper) |
| `--logdet-a` | 256 | a = d / eps^2 with d = 128, eps^2 = 0.5 (MCR^2 convention) |
| `--whiten-eps` | 0.001 | added to the covariance before the Cholesky factor |
| `--var-cov-weight` | 0.05 | copying weight in the control, = 2 / 40 as in the baseline |

Everything else (30 epochs, batch 8 x 32, BF16, AdamW, noise 1.0, seed 42) comes from
`configs/train_activematter_fall26.yaml`, the same file the baselines used.
