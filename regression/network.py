import torch.nn as nn
from torchvision import models


class AgeRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet34(weights="IMAGENET1K_V1")
        in_feat = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(in_feat, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats).squeeze(1)
