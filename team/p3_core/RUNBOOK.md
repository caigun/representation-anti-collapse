# P3 screening runs

The latest team chat sets screening to 10 epochs, seed 42, beta 10 and
queue 512. Run both `var` (control) and `whiten` (V2), keeping the existing
VICReg weights 2/40/2, batch 8 with 32 accumulation steps, BF16, learning
rate 0.001, noise 1.0, encoder, predictor and data splits.

This branch starts from main and incorporates P4 commit
`7fc041c77d512f758c541f74ff222f2ad6bc11ea`, which already contains the shared
pipeline and P3 core. P4's three supplied training logs identify that exact
revision, 10 epochs and 510 completed optimizer updates. Their config.yaml
files retain the baseline's 30-epoch value; the effective override is in the
start event of training.jsonl and checkpoint settings.

## Checks and execution

```bash
python -m team.p3_core.test_core
python -m team.p3_core.test_bf16
python -m team.p4_variants.test_variants
team/p3_core/submit_p3.sh smoke
# Check both Slurm states and logs before screening:
team/p3_core/submit_p3.sh screen
```

The P3 smoke stage overrides the shared four-batch default with 64 batches.
With batch 8, V2 first activates at batch 32 (256 rows). This exercises the
loss through a second optimizer update. Screening still uses all batches.

Use the Deep Learning course account from the course announcement, with
personal settings in ignored hpc.env. Keep this checkout and its config
fixed while jobs are queued or running. Inspect existing dataset and
environment readiness before preparing any missing prerequisites.

Each full screening job trains, exports 128-dimensional spatially averaged
codes, and runs the team's official-score wrapper on validation. Expected
folders are `var-b10-q512-e10-s42` and `whiten-b10-q512-e10-s42` under
`$HPC_RUN_DIR/team`. Collect score-val.json, encoder.pt, config.yaml and
training.jsonl, then generate the P3 results CSV with P2's collector.

Winner-seed runs and queue ablations depend on the team's winner decision.
The legacy winner command still requests 30 epochs; reconcile that stage
with the latest team decision before using it. Test scoring follows final
model selection.

## Numerical interpretation

The loss uses Cholesky whitening with epsilon 0.001. With positive epsilon,
the transformed covariance is regularized rather than exactly identity;
constant directions remain constant. The retained patch VICReg term is
therefore part of the anti-collapse mechanism. The queue stores detached
codes and restarts empty after resume; it takes 64 batches to refill 512
rows at batch size 8. Preserve these details in the Method section.
