"""A compact CNN built from PyTorch layers for 32x32 RGB images."""

from torch import nn


class ConvBlock(nn.Sequential):
    """Two convolution, batch-normalization, and ReLU stages plus pooling."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )


class CIFAR10CNN(nn.Module):
    """Three-block CNN; input [N, 3, 32, 32], output class logits [N, 10]."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout / 2),       # 32x32 -> 16x16
            ConvBlock(32, 64, dropout / 2),       # 16x16 -> 8x8
            ConvBlock(64, 128, dropout),         # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))
