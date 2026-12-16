# P2 results: collapse diagnostics (10-epoch runs)

Produced with `team/p2_diagnosis/diagnose.py` and `team/p2_diagnosis/collect_results.py`.
All runs are 10 epochs. 30-epoch runs are not included.

| Path | Contents |
| --- | --- |
| `p2_diagnostics_all_e10.csv` | One row per run: val and test MSE (official `score.py`, fingerprint `da90da7af110`), RankMe, between-clip share, channels with between-clip share < 1%, time-probe R^2, dead-channel fraction |
| `diagnostics/<run>.json` | Raw output of `diagnose.py` for each of the 17 runs |
| `whiten-b10-q512-e10-s44/` | P2's own training run (VICReg + whitening, beta 10, queue 512, seed 44): config, training log, val score, test score (scored once), diagnostics. Encoder weights are kept out of git (`*.pt` is ignored). |

Test scores in the CSV come from each run's `score-test.json` where present; val
scores come from `score-val.json` or the official validation score files.
The submitted leaderboard receipt is in `../submission/receipt_rm-rf.txt`.
