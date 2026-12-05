"""SimCLR is a pretraining method on the same randomly initialized ResNet-50."""

from torch import nn
from torchvision.models import resnet50


class SimCLR(nn.Module):
    def __init__(self, projection_dim=128, hidden_dim=2048):
        super().__init__()
        if projection_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Projection dimensions must be positive")
        self.encoder = resnet50(weights=None)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projector = nn.Sequential(
            nn.Linear(features, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim),
        )

    def encode(self, images):
        return self.encoder(images)

    def forward(self, images):
        return self.projector(self.encode(images))

    def encoder_state_dict(self):
        """Export no projection parameters and no supervised classifier."""
        return self.encoder.state_dict()
