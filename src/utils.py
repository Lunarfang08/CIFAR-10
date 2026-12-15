"""Configuration, reproducibility, device, and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(requested: str = "cpu") -> torch.device:
    # CPU is deliberate: the target machine is Intel macOS without CUDA/MPS.
    if requested not in ("auto", "cpu"):
        raise ValueError("This project is configured for CPU execution; use device: cpu or auto")
    return torch.device("cpu")


def save_checkpoint(path, model, optimizer, config, epoch, val_loss) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(),
         "optimizer_state_dict": optimizer.state_dict(),
         "config": config, "epoch": epoch, "val_loss": val_loss},
        path,
    )


def load_checkpoint(path, model, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint
