import torch
import torch.nn as nn
import torchvision.models as models


class CNNLSTM(nn.Module):
    """
    ResNet18 + 2-layer LSTM for temporal activity recognition.

    Changes vs v1
    -------------
    - 2 LSTM layers (was 1) with inter-layer dropout → more temporal capacity
    - Deeper classifier head: Linear → BN → ReLU → Dropout → Linear
    - Freeze only first 5 children (conv1..layer1) to let layer2-4 fine-tune
    - BatchNorm layers remain unfrozen so they adapt to the new domain
    """

    def __init__(self, num_classes: int = 2, lstm_hidden: int = 256,
                 lstm_layers: int = 2, freeze_layers: int = 5):
        super().__init__()

        # ── Backbone: ResNet18 ──────────────────────────────────────────────
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Strip final FC + AvgPool → keep spatial feature extractor
        backbone_layers = list(resnet.children())   # 10 children total
        self.feature_extractor = nn.Sequential(*backbone_layers[:-1])
        # Output: [B*T, 512, 1, 1]

        # Freeze only the earliest layers (conv1, bn1, relu, maxpool, layer1)
        # so that layer2, layer3, layer4 fine-tune to the surveillance domain
        for i, child in enumerate(self.feature_extractor.children()):
            if i < freeze_layers:
                for param in child.parameters():
                    param.requires_grad = False

        # ── Temporal module: 2-layer LSTM ───────────────────────────────────
        self.lstm = nn.LSTM(
            input_size  = 512,
            hidden_size = lstm_hidden,
            num_layers  = lstm_layers,
            batch_first = True,
            dropout     = 0.4,      # applied between LSTM layers
        )

        # ── Classifier head (deeper, with BN for stability) ─────────────────
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape

        # Merge batch & time dims → process all frames through CNN in one pass
        x        = x.view(B * T, C, H, W)              # [B*T, C, H, W]
        features = self.feature_extractor(x)            # [B*T, 512, 1, 1]
        features = features.view(B, T, -1)              # [B,  T, 512]

        lstm_out, _ = self.lstm(features)               # [B, T, hidden]
        out = self.classifier(lstm_out[:, -1, :])       # [B, num_classes]
        return out
