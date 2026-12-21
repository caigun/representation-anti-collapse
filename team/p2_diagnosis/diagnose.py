"""Collapse diagnostics for one finished run (owner: P2).

    python -m team.p2_diagnosis.diagnose RUN_DIR [--train-windows 3000]

RUN_DIR is any finished run folder with config.yaml and encoder.pt (a baseline
or a team run). Writes RUN_DIR/diagnostics.json with:

  rankme            effective rank of the pooled clip codes (1 = collapsed to a line,
                    128 = every direction used). Same formula as the repo's evaluator.
  spread_split      the plan's guess about VICReg: per channel,
                        total patch variance = within-clip variance + between-clip variance
                    VICReg only asks the total to be large. A small between-clip share means
                    clips look alike once pooled, even though patches vary.
  time_probe_r2     R^2 of a ridge regression predicting the window's start frame t0 from the
                    pooled code (fit on train, scored on val). High = the code spends room on
                    "when in the movie", which is nuisance for alpha and zeta.
  channel_std       spread of each pooled channel; channels below 1e-3 are dead.

Labels alpha and zeta are not used here; t0 comes from the loader index.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from physics_jepa.fall26 import dataset_for, loader_for, set_seed
from physics_jepa.utils.model_utils import ConvEncoder


@torch.inference_mode()
def extract(cfg, split, encoder, device, limit, batch_size, workers, seed):
    """Pooled codes, within-clip patch variance per channel, and t0 for (a subset of) one split."""
    view = dataset_for(cfg, split, labels=False)
    indices = list(range(len(view)))
    if limit is not None and limit < len(indices):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(indices), size=limit, replace=False).tolist())
    loader = loader_for(view, batch_size, workers, seed, device, indices)
    pooled, within = [], []
    for batch in loader:
        codes = encoder(batch["context"].to(device, dtype=torch.float32)).float()  # (B, C, H, W)
        flat = codes.flatten(2)                                                     # (B, C, H*W)
        pooled.append(flat.mean(dim=2).double().cpu())
        within.append(flat.var(dim=2, unbiased=False).double().cpu())
    t0 = np.array([view.dataset.index[i][2] for i in indices], dtype=np.float64)
    return torch.cat(pooled).numpy(), torch.cat(within).numpy(), t0


def rankme(pooled):
    centered = pooled - pooled.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular.sum() <= 0:
        return 0.0
    p = singular[singular > 0] / singular.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def spread_split(pooled, within):
    """Per channel: total = mean within-clip variance + variance of clip means (exact identity)."""
    within_mean = within.mean(axis=0)
    between = pooled.var(axis=0)
    total = within_mean + between
    share = np.divide(between, total, out=np.zeros_like(total), where=total > 0)
    return {
        "between_share_mean": float(share.mean()),
        "between_share_median": float(np.median(share)),
        "channels_between_share_below_1pct": int((share < 0.01).sum()),
        "total_variance_mean": float(total.mean()),
        "within_variance_mean": float(within_mean.mean()),
        "between_variance_mean": float(between.mean()),
        "channels": int(len(share)),
    }


def time_probe(train_x, train_t0, val_x, val_t0):
    scaler = StandardScaler().fit(train_x)
    # Ridge penalty chosen by cross-validation on train, like score.py's penalty grid.
    model = RidgeCV(alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)).fit(scaler.transform(train_x), train_t0)
    return float(model.score(scaler.transform(val_x), val_t0))


def channel_std(pooled):
    std = pooled.std(axis=0)
    return {"mean": float(std.mean()), "min": float(std.min()),
            "fraction_below_1e-3": float((std < 1e-3).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--train-windows", type=int, default=3000, help="random train subset for the probe")
    parser.add_argument("--val-windows", type=int, help="default: all 1,776")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.run / "config.yaml")
    device = torch.device(args.device)
    set_seed(args.seed)
    encoder = ConvEncoder(in_chans=cfg.dataset.num_chans, dims=cfg.model.dims,
                          num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames)
    encoder.load_state_dict(torch.load(args.run / "encoder.pt", map_location="cpu", weights_only=True))
    encoder.requires_grad_(False).eval().to(device)

    started = time.monotonic()
    tr = extract(cfg, "train", encoder, device, args.train_windows, args.batch_size, args.workers, args.seed)
    va = extract(cfg, "valid", encoder, device, args.val_windows, args.batch_size, args.workers, args.seed)
    result = {
        "run": str(args.run),
        "windows": {"train": len(tr[0]), "val": len(va[0])},
        "rankme": {"train": rankme(tr[0]), "val": rankme(va[0])},
        "spread_split": {"train": spread_split(tr[0], tr[1]), "val": spread_split(va[0], va[1])},
        "time_probe_r2": time_probe(tr[0], tr[2], va[0], va[2]),
        "channel_std": {"val": channel_std(va[0])},
        "seconds": round(time.monotonic() - started, 1),
    }
    out = args.out or args.run / "diagnostics.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
