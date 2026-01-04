import torch
import torch.nn as nn
import timm  # pip install timm

import torch
import torch.nn as nn
import timm

class DiabetesModel(nn.Module):
    def __init__(self, backbone="efficientnet_b0", num_classes=5):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=True, num_classes=0, global_pool="avg"
        )
        in_features = self.backbone.num_features
        self.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)   # output 5 classes instead of 1
        )

    def forward(self, x):
        feats = self.backbone(x)
        return self.fc(feats)  # logits (no sigmoid/softmax here!)



class HeartModel(nn.Module):
    def __init__(self, backbone="efficientnet_b0"):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="avg")
        in_features = self.backbone.num_features
        self.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        feats = self.backbone(x)
        return torch.sigmoid(self.fc(feats))
