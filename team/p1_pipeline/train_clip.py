"""Train the JEPA with the team's clip-level anti-collapse term (owner: P1).

This reuses physics_jepa.train_fall26 unchanged (same data order, optimizer,
schedule, BF16, checkpoints, resume and requeue handling). The only change is
the objective: the base loss (patch VICReg, or prediction only) plus
beta * R_clip from team.p3_core.clip_core.

Examples (run from the repository root, inside the container):
    # VICReg reference at screening length (clip term off)
    python -m team.p1_pipeline.train_clip --clip none --epochs 10 --output RUN_DIR
    # V3 log-det screening run
    python -m team.p1_pipeline.train_clip --clip logdet --beta 10 --queue 512 --epochs 10 --output RUN_DIR
    # Ablation: clip term only, no patch VICReg
    python -m team.p1_pipeline.train_clip --base none --clip logdet --beta 10 --output RUN_DIR
"""

import argparse
from pathlib import Path

from physics_jepa import train_fall26
from physics_jepa.utils.hydra import compose

BASELINE_BUILD = train_fall26.build_baseline  # the repo's builder, kept before we swap it


def run_name(settings):
    """Folder name for a run, following the plan's naming rule."""
    tail = f"e{settings['epochs']}-s{settings['seed']}"
    if settings["clip"] == "none":
        return f"{settings['base']}-ref-{tail}"  # e.g. vicreg-ref-e10-s42
    prefix = "" if settings["base"] == "vicreg" else "predonly+"
    return f"{prefix}{settings['clip']}-b{settings['beta']:g}-q{settings['queue']}-{tail}"  # e.g. logdet-b10-q512-e10-s42


def make_builder(settings):
    def build(cfg, criterion):  # train_fall26.train calls build_baseline(cfg, criterion)
        encoder, predictor, base = BASELINE_BUILD(cfg, settings["base"])
        if settings["clip"] == "none":
            return encoder, predictor, base
        from team.p3_core.clip_core import ClipObjective  # owned by P3
        objective = ClipObjective(
            base, settings["clip"], beta=settings["beta"], queue_size=settings["queue"],
            min_rows=settings["min_rows"], **term_options(settings),
        )
        return encoder, predictor, objective
    return build


def term_options(settings):
    clip = settings["clip"]
    if clip == "barlow":
        return {"mu": settings["barlow_mu"]}
    if clip == "logdet":
        return {"a": settings["logdet_a"]}
    if clip == "whiten":
        return {"eps": settings["whiten_eps"]}
    if clip == "var":
        return {"cov_weight": settings["var_cov_weight"]}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/train_activematter_fall26.yaml")
    parser.add_argument("--base", choices=("vicreg", "none"), default="vicreg",
                        help="vicreg = the VICReg baseline loss on patches; none = prediction only")
    parser.add_argument("--clip", choices=("none", "var", "whiten", "barlow", "logdet"), default="none",
                        help="none = no clip term (reference run); var = control; whiten = V2; barlow = V1; logdet = V3")
    parser.add_argument("--beta", type=float, default=10.0, help="weight of the clip term")
    parser.add_argument("--queue", type=int, default=512, help="pooled codes kept from earlier micro-batches; 0 = no queue")
    parser.add_argument("--min-rows", type=int, help="skip the clip term until this many rows (default per term)")
    parser.add_argument("--barlow-mu", type=float, default=0.005)
    parser.add_argument("--logdet-a", type=float, default=256.0,
                        help="V3 strength a = d / eps^2 with d = 128, eps^2 = 0.5 (the MCR^2 convention)")
    parser.add_argument("--whiten-eps", type=float, default=1e-3)
    parser.add_argument("--var-cov-weight", type=float, default=0.05)
    parser.add_argument("--output", type=Path, help="run folder (default: $RUN_ROOT/<run name>)")
    parser.add_argument("--run-root", type=Path, help="parent folder when --output is not given")
    parser.add_argument("--print-run-name", action="store_true", help="print the run folder name and exit")
    # The same options as physics_jepa.train_fall26, with the same defaults.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=10, help="optimizer updates")
    parser.add_argument("--max-batches", type=int, help="smoke tests only")
    args = parser.parse_args()

    cfg = compose(args.config)
    if cfg.dataset.name != "active_matter" or cfg.train.include_labels or cfg.train.distributed:
        parser.error("This entry point requires single-device, label-free Active Matter training.")

    settings = {
        # keys read by train_fall26.train
        "criterion": f"{args.base}+{args.clip}",
        "seed": args.seed, "device": args.device, "precision": args.precision, "workers": args.workers,
        "batch_size": cfg.train.batch_size if args.batch_size is None else args.batch_size,
        "epochs": cfg.train.num_epochs if args.epochs is None else args.epochs,
        "checkpoint_every": args.checkpoint_every, "max_batches": args.max_batches,
        # team settings; saved in the checkpoint, so a resume with other values is refused
        "base": args.base, "clip": args.clip, "beta": args.beta, "queue": args.queue,
        "min_rows": args.min_rows, "barlow_mu": args.barlow_mu, "logdet_a": args.logdet_a,
        "whiten_eps": args.whiten_eps, "var_cov_weight": args.var_cov_weight,
    }
    if min(settings["epochs"], settings["batch_size"], settings["checkpoint_every"]) < 1 or args.workers < 0:
        parser.error("Epochs, batch size and checkpoint interval must be positive, with zero or more workers.")
    if args.queue < 0 or args.beta < 0:
        parser.error("--queue and --beta must be zero or more.")

    if args.print_run_name:
        print(run_name(settings))
        return 0
    output = args.output
    if output is None:
        if args.run_root is None:
            parser.error("Give --output or --run-root.")
        output = args.run_root / run_name(settings)
    print(f"Run folder: {output}", flush=True)

    train_fall26.build_baseline = make_builder(settings)
    return train_fall26.train(cfg, settings, output)


if __name__ == "__main__":
    raise SystemExit(main())
