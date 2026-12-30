"""CNN architecture for face mask classification.

Extracted unchanged from Notebook 03 (identical class definitions appear in Notebooks 04 and 05).
Layer names (features / pool / flatten / dropout / classifier) determine the state-dict keys, so
they must not be renamed or restructured, or ``best_model.pth`` will no longer load.
"""

import torch
import torch.nn as nn

# Model configuration (Notebook 04, section 1.3)
IN_CHANNELS = 3
BLOCK_CHANNELS = (32, 64, 128, 256)
DROPOUT_RATE = 0.4
EXPECTED_PARAMETERS = 1_173_987


class FaceMaskCNN(nn.Module):
    """Four-block CNN that maps an RGB image to raw class logits."""

    def __init__(self, num_classes, dropout_rate, in_channels=3, block_channels=(32, 64, 128, 256)):
        super().__init__()

        blocks, previous = [], in_channels
        for channels in block_channels:
            blocks.append(self._conv_block(previous, channels))
            previous = channels
        self.features = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))      # global average pooling: (N, C, H, W) -> (N, C, 1, 1)
        self.flatten = nn.Flatten()                   # (N, C, 1, 1) -> (N, C)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(previous, num_classes)

    @staticmethod
    def _conv_block(in_channels, out_channels):
        """Two 3x3 conv layers (BatchNorm + ReLU each), then 2x2 max pooling that halves height and width."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(self.pool(x))
        x = self.dropout(x)
        return self.classifier(x)                     # raw logits: no Softmax here


def main():
    """Architecture sanity check (Notebook 03, section 'Architecture sanity checks'). No training."""
    num_classes = 3
    model = FaceMaskCNN(num_classes=num_classes, dropout_rate=DROPOUT_RATE).eval()
    dummy = torch.randn(2, IN_CHANNELS, 128, 128, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        feature_maps = model.features(dummy)
        logits = model(dummy)

    assert feature_maps.shape == (2, 256, 8, 8), f"Unexpected feature map shape {tuple(feature_maps.shape)}"
    assert logits.shape == (2, num_classes), f"Unexpected output shape {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "Logits contain NaN or Inf."
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert parameters == EXPECTED_PARAMETERS, f"Unexpected parameter count: {parameters:,}"

    print("After conv blocks:   ", tuple(feature_maps.shape))
    print("Output logits shape: ", tuple(logits.shape))
    print(f"Trainable parameters: {parameters:,}")


if __name__ == "__main__":
    main()
