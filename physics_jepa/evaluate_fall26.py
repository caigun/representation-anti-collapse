"""Frozen linear probing, kNN regression, and collapse diagnostics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.neighbors import KNeighborsRegressor

from .fall26 import PARAMETERS, atomic_save, dataset_for, loader_for, set_seed
from .utils.model_utils import ConvEncoder


@torch.inference_mode()
def extract(cfg, split, encoder, args, device):
    dataset = dataset_for(cfg, split, labels=True)
    indices = None
    if args.max_batches is not None:
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        indices = indices[:args.batch_size * args.max_batches]
    loader = loader_for(dataset, args.batch_size, args.workers, args.seed, device, indices)
    features, pooled, labels = [], [], []
    for batch in loader:
        context = batch["context"].to(device, dtype=torch.float32, non_blocking=True)
        embedding = encoder(context).float()
        features.append(embedding.flatten(1).cpu())
        pooled.append(embedding.mean(dim=(-2, -1)).cpu())
        labels.append(batch["physical_params"].to(torch.float64))
    x, p, y = map(torch.cat, (features, pooled, labels))
    if y.ndim != 2 or y.shape[1] != len(PARAMETERS):
        raise ValueError(f"Expected one scalar per parameter in {split}, got {y.shape}")
    if not all(torch.isfinite(value).all() for value in (x, p, y)):
        raise ValueError(f"Found non-finite features or parameter labels in {split}")
    print(f"{split}: extracted {len(x)} frozen embeddings of dimension {x.shape[1]}", flush=True)
    return x, p, y


def fit_probe(x, y, device, epochs, seed):
    # Only this affine layer is optimized. The encoder is outside the optimizer.
    layer = torch.nn.Linear(x.shape[1], y.shape[1]).to(device)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    x = x.to(device)
    y = y.to(device, dtype=torch.float32)
    for _ in range(epochs):
        for indices in torch.randperm(len(x), generator=generator).split(256):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(layer(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
        schedule.step()
    return layer.eval()


def mse(predicted, expected):
    values = (predicted - expected).square().mean(dim=0)
    return {"mse": float(values.mean()), **{
        name: float(value) for name, value in zip(PARAMETERS, values)
    }}


def collapse_stats(embedding):
    centered = embedding.double() - embedding.double().mean(dim=0)
    singular = torch.linalg.svdvals(centered)
    rankme = 0.0
    if singular.sum() > 0:
        probabilities = singular[singular > 0] / singular.sum()
        rankme = float(torch.exp(-(probabilities * probabilities.log()).sum()))
    std = centered.square().mean(dim=0).sqrt()
    return {
        "pooled_dimension": embedding.shape[1],
        "rankme_centered": rankme,
        "mean_channel_std": float(std.mean()),
        "fraction_channels_std_below_1e-3": float((std < 1e-3).double().mean()),
        "top_singular_value_fraction": float(singular[0] / singular.sum()) if rankme else 0.0,
    }


def report_split(x, pooled, raw_labels, mean, std, probe, neighbors, device):
    labels = (raw_labels - mean) / std
    with torch.inference_mode():
        linear = probe(x.to(device)).cpu().double()
    knn = torch.as_tensor(neighbors.predict(x.numpy()), dtype=torch.float64)
    mean_prediction = torch.zeros_like(labels)
    by_parameters = []
    for pair in torch.unique(raw_labels, dim=0):
        mask = (raw_labels == pair).all(dim=1)
        by_parameters.append({
            **dict(zip(PARAMETERS, pair.tolist())), "windows": int(mask.sum()),
            "linear": mse(linear[mask], labels[mask]), "knn": mse(knn[mask], labels[mask]),
        })
    return {
        "windows": len(x), "linear": mse(linear, labels), "knn": mse(knn, labels),
        "train_mean": mse(mean_prediction, labels), "collapse": collapse_stats(pooled),
        "by_parameter_pair": by_parameters,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Completed baseline output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe-epochs", type=int)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, help="Smoke validation only")
    parser.add_argument("--final-test", action="store_true", help="Evaluate the reserved test split")
    args = parser.parse_args()
    sizes = (args.k, args.batch_size, args.max_batches, args.probe_epochs)
    if any(value is not None and value < 1 for value in sizes) or args.workers < 0:
        parser.error("Evaluation sizes must be positive.")
    if args.final_test and args.max_batches is not None:
        parser.error("Smoke evaluations cannot access the test split.")
    cfg = OmegaConf.load(args.run / "config.yaml")
    progress = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
    revision = progress.get("source_revision")
    expected_revision = os.environ.get("FALL26_SOURCE_REVISION")
    if expected_revision and revision != expected_revision:
        parser.error("Checkpoint source revision differs or is missing.")
    settings = progress["settings"]
    if progress["progress"]["epoch"] != settings["epochs"]:
        raise ValueError("Evaluation requires a completed training checkpoint.")
    if args.final_test and settings["max_batches"] is not None:
        parser.error("The test split is reserved for completed full training runs.")
    if args.final_test and not (args.run / "evaluation-valid.json").is_file():
        parser.error("Run validation before final test evaluation.")
    device = torch.device(args.device)
    set_seed(args.seed)
    encoder = ConvEncoder(
        in_chans=cfg.dataset.num_chans, dims=cfg.model.dims,
        num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames,
    )
    encoder.load_state_dict(torch.load(args.run / "encoder.pt", map_location="cpu", weights_only=True))
    encoder.requires_grad_(False).eval().to(device)

    train_x, train_pooled, train_y = extract(cfg, "train", encoder, args, device)
    mean = train_y.mean(dim=0)
    std = train_y.std(dim=0, unbiased=False)
    if (std <= 0).any():
        raise ValueError("The probe training labels must have positive variance for both parameters.")
    if args.k > len(train_y):
        parser.error(f"k ({args.k}) exceeds the number of probe training windows ({len(train_y)}).")
    normalized = (train_y - mean) / std
    epochs = args.probe_epochs if args.probe_epochs is not None else cfg.ft.num_epochs
    protocol = {"seed": args.seed, "k": args.k, "probe_epochs": epochs,
                "batch_size": args.batch_size, "max_batches": args.max_batches}
    if args.final_test:
        validation = json.loads((args.run / "evaluation-valid.json").read_text())
        if validation["protocol"] != protocol:
            parser.error("Final test must reuse the protocol recorded by the full validation evaluation.")
        if validation.get("source_revision") != revision:
            parser.error("Final test requires a validation report from the same source revision.")

    probe = fit_probe(train_x, normalized, device, epochs, args.seed)
    neighbors = KNeighborsRegressor(n_neighbors=args.k, algorithm="brute", weights="uniform")
    neighbors.fit(train_x.numpy(), normalized.numpy())
    split = "test" if args.final_test else "valid"
    evaluation_x, evaluation_pooled, evaluation_y = extract(cfg, split, encoder, args, device)
    result = {
        "criterion": settings["criterion"], "parameter_order": list(PARAMETERS),
        "source_revision": revision,
        "protocol": protocol,
        "normalization": {"train_mean": mean.tolist(), "train_std": std.tolist()},
        "train": {"windows": len(train_x), "collapse": collapse_stats(train_pooled)},
        split: report_split(evaluation_x, evaluation_pooled, evaluation_y, mean, std,
                            probe, neighbors, device),
    }
    output = args.run / f"evaluation-{split}.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not args.final_test:
        atomic_save({key: value.detach().cpu() for key, value in probe.state_dict().items()},
                    args.run / "linear-probe.pt")
    os.replace(temporary, output)
    print(f"{split} MSE: linear={result[split]['linear']['mse']:.6f}, "
          f"kNN={result[split]['knn']['mse']:.6f}. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
