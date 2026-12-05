"""ResNet-50 classification models with random, SSL, or official ImageNet weights."""

from pathlib import Path
from collections.abc import Mapping

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


def build_resnet50(num_classes=80, pretrained=False, cache_dir=None):
    """Build an unfrozen ResNet-50 with raw classification logits.

    TorchVision's DEFAULT is ImageNet1K_V2.  Its checkpoint is downloaded only
    from the official download.pytorch.org URL recorded in the weights enum.
    Passing a cache directory keeps that download inside this project.
    """
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if pretrained and cache_dir is not None:
        model = resnet50(weights=None)
        weights = ResNet50_Weights.DEFAULT
        state = torch.hub.load_state_dict_from_url(
            weights.url, model_dir=str(Path(cache_dir)),
            progress=True, check_hash=True, map_location="cpu",
        )
        model.load_state_dict(state)
    else:
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_encoder(model, checkpoint, map_location="cpu"):
    """Load only ResNet encoder weights; leave the downstream head untouched.

    Accept an encoder state dictionary or an SSL checkpoint with an ``encoder``
    entry. Paths must point to trusted checkpoints produced by this project.
    Missing backbone weights or unexpected projection-head weights raise errors.
    """
    if isinstance(checkpoint, (str, Path)):
        from src.utils.checkpoint import load_checkpoint
        checkpoint = load_checkpoint(checkpoint, map_location=map_location)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a path or encoder state dictionary")
    state = checkpoint.get("encoder", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("Checkpoint encoder must be a state dictionary")
    if any(key.startswith("fc.") for key in state):
        raise ValueError("Encoder checkpoint must not include a classifier")
    incompatible = model.load_state_dict(state, strict=False)
    expected_missing = {"fc.weight", "fc.bias"}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError(
            f"Incompatible encoder: missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return model
