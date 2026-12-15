"""ResNet18 adapted for CIFAR-10."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes: int = 10, pretrained: bool = True, freeze_backbone: bool = False):
    """Create ResNet18; pretrained weights are downloaded by torchvision if needed."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = resnet18(weights=weights)
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                "Could not load pretrained ResNet18 weights. Check network/cache or set model.pretrained: false."
            ) from exc
        raise

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
