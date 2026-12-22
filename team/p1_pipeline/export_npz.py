"""Export frozen encoder codes to the .npz that the course's score.py reads (owner: P1).

    python -m team.p1_pipeline.export_npz RUN_DIR [--out RUN_DIR/embeddings.npz]

RUN_DIR is any finished run folder with config.yaml and encoder.pt: a baseline
($HPC_RUN_DIR/baseline/vicreg/seed-42) or a team run.

For each split the file holds, in the loader's own order (no shuffling):
    X_<split>    N x d codes; d = 128 for mean pooling (score.py allows at most 1,024)
    y_<split>    N x 2 raw labels (alpha, zeta), as read by the repo's ActiveMatterView
    ids_<split>  N strings "file:object:t0", built from the loader's ds.index
    num_frames   the config's num_frames
Only the 4 context frames go through the encoder, as in evaluate_fall26.py.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from physics_jepa.fall26 import dataset_for, loader_for, set_seed
from physics_jepa.utils.model_utils import ConvEncoder

SPLITS = {"train": "train", "val": "valid", "test": "test"}  # score.py name -> loader split name
EXPECTED = {"train": 12950, "val": 1776, "test": 1924}         # windows with 4 frames


def pooled(embedding, how):
    """(B, C, H, W) patch codes -> (B, d) clip codes."""
    mean = embedding.mean(dim=(-2, -1))
    if how == "mean":
        return mean                                       # d = 128
    if how == "meanstd":
        return torch.cat([mean, embedding.std(dim=(-2, -1))], dim=1)  # d = 256
    raise ValueError(how)


@torch.inference_mode()
def export_split(cfg, split, encoder, args, device):
    view = dataset_for(cfg, split, labels=True)
    index = view.dataset.index
    n = len(view)
    indices = None
    if args.max_batches is not None:  # smoke tests only: score.py will refuse a partial file
        n = min(n, args.batch_size * args.max_batches)
        indices = list(range(n))
    loader = loader_for(view, args.batch_size, args.workers, 0, device, indices)
    codes, labels = [], []
    for batch in loader:
        context = batch["context"].to(device, dtype=torch.float32, non_blocking=True)
        codes.append(pooled(encoder(context).float(), args.pool).cpu())
        labels.append(batch["physical_params"].to(torch.float64))
    X = torch.cat(codes).numpy().astype(np.float32)
    y = torch.cat(labels).numpy()
    ids = np.array([f"{name}:{obj}:{t0}" for name, obj, t0 in index[:n]], dtype=str)
    if not (len(X) == len(y) == len(ids)):
        raise ValueError(f"{split}: {len(X)} codes, {len(y)} labels, {len(ids)} ids")
    if not np.isfinite(X).all():
        raise ValueError(f"{split}: codes contain NaN or inf (collapsed or diverged run?)")
    return X, y, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="finished run folder with config.yaml and encoder.pt")
    parser.add_argument("--out", type=Path, help="default: RUN/embeddings.npz (RUN/embeddings-<pool>.npz if not mean)")
    parser.add_argument("--pool", choices=("mean", "meanstd"), default="mean")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, help="smoke tests only")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.run / "config.yaml")
    device = torch.device(args.device)
    set_seed(0)
    encoder = ConvEncoder(in_chans=cfg.dataset.num_chans, dims=cfg.model.dims,
                          num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames)
    encoder.load_state_dict(torch.load(args.run / "encoder.pt", map_location="cpu", weights_only=True))
    encoder.requires_grad_(False).eval().to(device)

    arrays = {"num_frames": np.array(int(cfg.dataset.num_frames))}
    for name, split in SPLITS.items():
        started = time.monotonic()
        X, y, ids = export_split(cfg, split, encoder, args, device)
        arrays.update({f"X_{name}": X, f"y_{name}": y, f"ids_{name}": ids})
        print(f"{name}: {X.shape[0]} windows x {X.shape[1]} numbers in {time.monotonic() - started:.0f} s", flush=True)
        if args.max_batches is None and int(cfg.dataset.num_frames) == 4 and len(X) != EXPECTED[name]:
            print(f"WARNING {name}: {len(X)} windows, the course expects {EXPECTED[name]}; "
                  "score.py will refuse this file unless the dataset differs on purpose", flush=True)

    out = args.out or args.run / ("embeddings.npz" if args.pool == "mean" else f"embeddings-{args.pool}.npz")
    temporary = out.with_name(out.name + ".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(out)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
