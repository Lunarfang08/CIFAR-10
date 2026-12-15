"""CIFAR-10 model architectures."""

from .cnn import CIFAR10CNN
from .resnet import build_resnet18

__all__ = ["CIFAR10CNN", "build_resnet18"]
