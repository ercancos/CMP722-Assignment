"""Losses consume logits/projections; supervised BCE never consumes sigmoid."""

import torch
from torch import nn
from torch.nn import functional as F


class NTXentLoss(nn.Module):
    """Symmetric single-GPU SimCLR loss over 2N views, excluding self-pairs.

    Similarities and log-softmax are computed in float32 even inside AMP.
    This is a local-batch objective; no distributed all-gather is performed.
    """
    def __init__(self, temperature=0.2):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)

    def forward(self, z1, z2):
        if z1.ndim != 2 or z1.shape != z2.shape:
            raise ValueError("Expected matching N x D projection tensors")
        batch_size = z1.shape[0]
        if batch_size < 2:
            raise ValueError("SimCLR requires at least two source images per batch")
        with torch.autocast(device_type=z1.device.type, enabled=False):
            projections = F.normalize(torch.cat((z1, z2), dim=0).float(), dim=1)
            logits = projections @ projections.T / self.temperature
            self_pairs = torch.eye(2 * batch_size, dtype=torch.bool, device=logits.device)
            logits = logits.masked_fill(self_pairs, float("-inf"))
            positives = (torch.arange(2 * batch_size, device=logits.device) + batch_size) % (2 * batch_size)
            return F.cross_entropy(logits, positives)
