"""Train one course baseline from scratch with resumable optimizer updates."""

import argparse
import math
import signal
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from .fall26 import atomic_save, dataset_for, loader_for, log_event, set_seed, source_revision
from .model import get_model_and_loss_cnn, vicreg_loss_bcs
from .utils.hydra import compose
from .utils.model_utils import cosine_schedule_array


def prediction_only(x, y, sim_coeff):
    prediction = F.mse_loss(x, y)
    return {"loss": sim_coeff * prediction, "repr_loss": prediction}


def build_baseline(cfg, criterion):
    train = cfg.train
    encoder, predictor, loss = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans, sim_coeff=train.sim_coeff,
        std_coeff=train.std_coeff, cov_coeff=train.cov_coeff,
    )
    if criterion == "sigreg":
        loss = partial(vicreg_loss_bcs, sim_coeff=train.sim_coeff,
                       bcs_coeff=train.bcs_coeff, num_slices=train.num_slices)
    elif criterion == "none":
        loss = partial(prediction_only, sim_coeff=train.sim_coeff)
    return encoder, predictor, loss


def batch_loss(batch, encoder, predictor, objective, device, amp, noise):
    context = batch["context"].to(device, dtype=torch.float32, non_blocking=True)
    target = batch["target"].to(device, dtype=torch.float32, non_blocking=True)
    if noise:
        context.add_(torch.randn_like(context), alpha=noise)
        target.add_(torch.randn_like(target), alpha=noise)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        prediction = predictor(encoder(context))
        embedding = encoder(target)
    # Upstream criteria expect B,C,T,H,W and compute their statistics in FP32.
    return objective(prediction.float().unsqueeze(2), embedding.float().unsqueeze(2))


def train(cfg, settings, out):
    revision = source_revision()
    device = torch.device(settings["device"])
    amp = settings["precision"] == "bf16"
    if amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 requires a compatible CUDA device. Use --precision fp32 otherwise.")
    set_seed(settings["seed"])
    data = dataset_for(cfg, "train")
    encoder, predictor, objective = build_baseline(cfg, settings["criterion"])
    encoder.to(device)
    predictor.to(device)
    parameters = list(encoder.parameters()) + list(predictor.parameters())
    num_params = sum(p.numel() for p in parameters)
    if not 0 < num_params < 100_000_000:
        raise ValueError(f"Model has {num_params:,} parameters and exceeds the course limit.")
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, betas=(0.9, 0.95)
    )
    batch_size = settings["batch_size"]
    batches = math.ceil(len(data) / batch_size)
    if settings["max_batches"] is not None:
        batches = min(batches, settings["max_batches"])
    accumulation = max(1, cfg.train.target_global_batch_size // batch_size)
    updates_per_epoch = math.ceil(batches / accumulation)
    schedule = cosine_schedule_array(
        base_value=cfg.train.lr, final_value=cfg.train.min_lr,
        steps=updates_per_epoch * settings["epochs"],
        warmup_steps=min(updates_per_epoch * cfg.train.lr_scheduler_warmup_epochs,
                         max(0, updates_per_epoch * settings["epochs"] - 1)),
        start_warmup_value=cfg.train.min_lr,
    )
    if len(schedule) == 1:
        schedule[0] = cfg.train.lr

    out.mkdir(parents=True, exist_ok=True)
    log = out / "training.jsonl"
    checkpoint = out / "last.pt"
    resolved = OmegaConf.to_container(cfg, resolve=True)
    progress = {"epoch": 0, "batch": 0, "updates": 0, "seconds": 0.0,
                "peak_vram_bytes": 0, "loss_sum": {}, "samples": 0}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("source_revision") != revision:
            raise ValueError("Checkpoint source revision differs or is missing. Use a new output directory.")
        if state["settings"] != settings or state["config"] != resolved:
            raise ValueError("Checkpoint configuration differs. Use a different output directory.")
        encoder.load_state_dict(state["encoder"])
        predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        progress = state["progress"]
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    started = time.monotonic()
    previous_seconds = progress["seconds"]
    peak = progress["peak_vram_bytes"]
    interrupted = False

    def on_signal(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)

    def save():
        progress["seconds"] = previous_seconds + time.monotonic() - started
        if device.type == "cuda":
            progress["peak_vram_bytes"] = max(peak, torch.cuda.max_memory_allocated(device))
        atomic_save({
            "source_revision": revision,
            "settings": settings, "config": resolved, "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(), "optimizer": optimizer.state_dict(),
            "progress": progress, "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, checkpoint)

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    log_event(log, event="start", **settings, source_revision=revision, gpu=gpu, parameters=num_params,
              windows=len(data), batches=batches, accumulation=accumulation,
              start_epoch=progress["epoch"], start_batch=progress["batch"])

    for epoch in range(progress["epoch"], settings["epochs"]):
        seed = settings["seed"] + epoch
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(data), generator=generator).tolist()
        start = progress["batch"]
        loader = loader_for(data, batch_size, settings["workers"], seed, device,
                            indices[start * batch_size:batches * batch_size])
        optimizer.zero_grad(set_to_none=True)
        losses = progress["loss_sum"]
        for index, batch in enumerate(loader, start):
            actual = len(batch["context"])
            group_start = index // accumulation * accumulation
            group_end = min(group_start + accumulation, batches)
            group_samples = min(group_end * batch_size, len(data)) - group_start * batch_size
            metrics = batch_loss(batch, encoder, predictor, objective, device, amp, cfg.train.noise_std)
            values = {name: float(value.detach()) for name, value in metrics.items()}
            if not all(math.isfinite(v) for v in values.values()):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {index}: {values}")
            (metrics["loss"] * (actual / group_samples)).backward()
            for name, value in values.items():
                losses[name] = losses.get(name, 0.0) + value * actual
            progress["samples"] += actual
            if (index + 1) % cfg.train.report_every == 0 or index == start:
                log_event(log, event="batch", epoch=epoch + 1, batch=index + 1,
                          seconds=previous_seconds + time.monotonic() - started, losses=values)
            if index + 1 == group_end:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = float(schedule[progress["updates"]])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                progress["updates"] += 1
                progress["batch"] = index + 1
                finished_epoch = progress["batch"] == batches
                if finished_epoch:
                    log_event(log, event="epoch", epoch=epoch + 1, updates=progress["updates"],
                              losses={key: val / progress["samples"] for key, val in losses.items()})
                    progress.update(epoch=epoch + 1, batch=0, loss_sum={}, samples=0)
                if interrupted or finished_epoch or progress["updates"] % settings["checkpoint_every"] == 0:
                    save()
                if interrupted:
                    log_event(log, event="checkpointed_for_restart",
                              next_epoch=progress["epoch"], next_batch=progress["batch"])
                    return 75

    atomic_save(encoder.state_dict(), out / "encoder.pt")
    log_event(log, event="finished", updates=progress["updates"], seconds=progress["seconds"],
              peak_vram_bytes=progress["peak_vram_bytes"])
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_activematter_fall26.yaml")
    parser.add_argument("--criterion", choices=("vicreg", "sigreg", "none"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Optimizer updates")
    parser.add_argument("--max-batches", type=int, help="Smoke tests only")
    args = parser.parse_args()
    cfg = compose(args.config)
    if cfg.dataset.name != "active_matter" or cfg.train.include_labels or cfg.train.distributed:
        parser.error("This entry point requires single-device, label-free Active Matter training.")
    settings = {key: val for key, val in vars(args).items() if key not in {"output", "config"}}
    settings["epochs"] = cfg.train.num_epochs if args.epochs is None else args.epochs
    settings["batch_size"] = cfg.train.batch_size if args.batch_size is None else args.batch_size
    if min(settings["epochs"], settings["batch_size"], settings["checkpoint_every"]) < 1 or args.workers < 0:
        parser.error("Epochs, batch size, and checkpoint interval must be positive, with zero or more workers.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive.")
    return train(cfg, settings, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
