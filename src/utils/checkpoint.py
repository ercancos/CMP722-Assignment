"""Atomic checkpoints for trusted project files, including optimizer and RNG."""

import os
from pathlib import Path
import tempfile

import torch


def save_checkpoint(state, path):
    """Atomic replacement prevents interrupted writes corrupting the last save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def load_checkpoint(path, map_location="cpu"):
    """Load trusted local checkpoints only.

    RNG snapshots contain NumPy objects, requiring weights_only=False. Never
    pass untrusted third-party pickle checkpoints to this function.
    Official ImageNet weights use the separate hash-checked TorchVision path.
    """
    return torch.load(Path(path), map_location=map_location, weights_only=False)
