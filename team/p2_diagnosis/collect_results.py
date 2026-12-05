"""Collect every run's scores and diagnostics into one table (owner: P2).

    python -m team.p2_diagnosis.collect_results ROOT [ROOT ...] [--out results.csv]
    python -m team.p2_diagnosis.collect_results --merge p1.csv p3.csv p4.csv --out all.csv

ROOT is searched for run folders (any folder with training.jsonl). Typical roots:
    $HPC_RUN_DIR/team        team runs (train_clip.sbatch)
    $HPC_RUN_DIR/baseline    the 3 baselines (after score_run.sbatch)
Each teammate runs this on their own scratch and shares the CSV; P2 merges them.

Writes:
    <out>              one row per run
    <out>-summary.csv  one row per setup (all seeds together): mean and spread of the val MSEs
and prints the summary sorted by the Day 3 decision metric:
    mean_of_linear_and_knn = (linear val MSE + kNN val MSE) / 2   (lower is better)
Test numbers (score-test.json) are included when present but never used for sorting.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

COLUMNS = [
    "run", "path", "base", "clip", "beta", "queue", "epochs", "seed",
    "val_linear", "val_knn", "val_mean", "val_linear_alpha", "val_linear_zeta", "val_knn_alpha",
    "val_knn_zeta", "ridge_penalty", "knn_k", "test_linear", "test_knn",
    "rankme_val", "between_share_val", "dead_channels_val", "time_probe_r2",
    "gpu_hours", "peak_vram_gb", "finished",
]


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def training_info(path):
    start, finished, last_seconds = {}, False, 0.0
    peak = 0
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("event") == "start" and not start:
            start = event
        if "seconds" in event:
            last_seconds = max(last_seconds, float(event["seconds"]))
        if event.get("event") == "finished":
            finished = True
            peak = event.get("peak_vram_bytes", 0)
    return start, finished, last_seconds, peak


def setup_of(start):
    """Base, clip, beta and queue from the start event; baselines only have a criterion."""
    if "clip" in start:
        return start["base"], start["clip"], start["beta"], start["queue"]
    return {"vicreg": "vicreg", "sigreg": "sigreg", "none": "none"}.get(start.get("criterion"), "?"), "none", "", ""


def row_for(folder):
    start, finished, seconds, peak = training_info(folder / "training.jsonl")
    base, clip, beta, queue = setup_of(start)
    name = f"{folder.parent.name}-{folder.name}" if folder.name.startswith("seed-") else folder.name
    row = {"run": name,  # baselines live in <criterion>/seed-42, so they become e.g. vicreg-seed-42
           "path": str(folder), "base": base, "clip": clip, "beta": beta, "queue": queue,
           "epochs": start.get("epochs", ""), "seed": start.get("seed", ""),
           "gpu_hours": round(seconds / 3600, 2), "peak_vram_gb": round(peak / 1e9, 1), "finished": finished}
    val = read_json(folder / "score-val.json")
    if val:
        row.update(val_linear=val["linear"]["mse"], val_knn=val["knn"]["mse"],
                   val_mean=val["mean_of_linear_and_knn"],
                   val_linear_alpha=val["linear"]["alpha"], val_linear_zeta=val["linear"]["zeta"],
                   val_knn_alpha=val["knn"]["alpha"], val_knn_zeta=val["knn"]["zeta"],
                   ridge_penalty=val["linear"]["ridge_penalty"], knn_k=val["knn"]["k"])
    test = read_json(folder / "score-test.json")
    if test:
        row.update(test_linear=test["linear"]["mse"], test_knn=test["knn"]["mse"])
    diag = read_json(folder / "diagnostics.json")
    if diag:
        row.update(rankme_val=round(diag["rankme"]["val"], 2),
                   between_share_val=round(diag["spread_split"]["val"]["between_share_mean"], 4),
                   dead_channels_val=diag["channel_std"]["val"]["fraction_below_1e-3"],
                   time_probe_r2=round(diag["time_probe_r2"], 3))
    return row


def summarise(rows):
    groups = {}
    for row in rows:
        if row.get("val_mean") in (None, ""):
            continue
        key = (row["base"], row["clip"], str(row["beta"]), str(row["queue"]), str(row["epochs"]))
        groups.setdefault(key, []).append(row)
    summary = []
    for (base, clip, beta, queue, epochs), members in groups.items():
        entry = {"base": base, "clip": clip, "beta": beta, "queue": queue, "epochs": epochs, "seeds": len(members)}
        for metric in ("val_linear", "val_knn", "val_mean"):
            values = [float(m[metric]) for m in members]
            entry[metric] = round(statistics.mean(values), 4)
            entry[f"{metric}_sd"] = round(statistics.stdev(values), 4) if len(values) > 1 else ""
        summary.append(entry)
    return sorted(summary, key=lambda e: e["val_mean"])


def write_csv(path, rows, columns):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path)
    parser.add_argument("--merge", nargs="*", type=Path, default=[], help="CSV files from teammates to combine")
    parser.add_argument("--out", type=Path, default=Path("results.csv"))
    args = parser.parse_args()

    rows = []
    for root in args.roots:
        for log in sorted(root.rglob("training.jsonl")):
            if "/smoke/" in str(log):
                continue
            rows.append(row_for(log.parent))
    for path in args.merge:
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    write_csv(args.out, rows, COLUMNS)

    summary = summarise(rows)
    summary_columns = ["base", "clip", "beta", "queue", "epochs", "seeds",
                       "val_mean", "val_mean_sd", "val_linear", "val_linear_sd", "val_knn", "val_knn_sd"]
    summary_path = args.out.with_name(args.out.stem + "-summary.csv")
    write_csv(summary_path, summary, summary_columns)
    print(f"{len(rows)} runs -> {args.out}; {len(summary)} setups -> {summary_path}")
    print(f"{'base':<7} {'clip':<7} {'beta':>5} {'queue':>5} {'ep':>3} {'n':>2} {'val mean':>9} {'linear':>7} {'kNN':>7}")
    for e in summary:
        print(f"{e['base']:<7} {e['clip']:<7} {e['beta']:>5} {e['queue']:>5} {e['epochs']:>3} {e['seeds']:>2} "
              f"{e['val_mean']:>9.4f} {e['val_linear']:>7.4f} {e['val_knn']:>7.4f}")


if __name__ == "__main__":
    main()
