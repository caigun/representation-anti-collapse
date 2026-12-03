"""Shared data and reproducibility utilities for the Active Matter project."""

import json
import os
import random
import subprocess
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .data import WellDatasetForJEPA


PARAMETERS = ("alpha", "zeta")


def source_revision():
    revision = os.environ.get("FALL26_SOURCE_REVISION")
    if revision:
        return revision
    root = Path(__file__).resolve().parents[1]
    command = ["git", "-C", root]
    if subprocess.check_output([*command, "status", "--porcelain"], text=True).strip():
        raise ValueError("Commit the source tree before training.")
    return subprocess.check_output([*command, "rev-parse", "--verify", "HEAD"], text=True).strip()


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


class ActiveMatterView(Dataset):
    """Select the tensors used by training or frozen evaluation."""

    def __init__(self, dataset, labels):
        self.dataset = dataset
        self.parameters = {} if labels else None
        if labels:
            for filename in dataset.physical_params_idx:
                with h5py.File(dataset.data_dir / filename, "r") as shard:
                    self.parameters[filename] = torch.tensor(
                        [shard["scalars"][name][()] for name in PARAMETERS]
                    )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if self.parameters is None:
            return {"context": sample["context"], "target": sample["target"]}
        filename, _, _ = self.dataset.index[index]
        return {"context": sample["context"], "physical_params": self.parameters[filename]}


def dataset_for(cfg, split, labels=False):
    dataset = WellDatasetForJEPA(
        data_dir=Path(os.environ["THE_WELL_DATA_DIR"]) / "active_matter",
        num_frames=cfg.dataset.num_frames,
        split=split,
        stride=cfg.dataset.offset,
        resolution=(cfg.dataset.resolution,) * 2,
        rdcc_nbytes=16 * 1024**2,
    )
    return ActiveMatterView(dataset, labels)


def loader_for(dataset, batch_size, workers, seed, device, indices=None):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset if indices is None else Subset(dataset, indices),
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def log_event(path, **event):
    line = json.dumps(event, sort_keys=True, allow_nan=False)
    with path.open("a") as stream:
        print(line, file=stream)
    print(line, flush=True)
