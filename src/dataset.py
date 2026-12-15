"""CIFAR-10 transforms, deterministic train/validation split, and loaders."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 32, mean=CIFAR10_MEAN, std=CIFAR10_STD):
    resize = [] if image_size == 32 else [transforms.Resize((image_size, image_size))]
    normalize = transforms.Normalize(mean, std)
    train = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
         *resize, transforms.ToTensor(), normalize]
    )
    evaluate = transforms.Compose([*resize, transforms.ToTensor(), normalize])
    return train, evaluate


def build_loaders(data_dir="data", batch_size=128, validation_fraction=0.1,
                  num_workers=0, seed=42, image_size=32, mean=CIFAR10_MEAN, std=CIFAR10_STD):
    """Return train, validation and test loaders; validation/test have no augmentation."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    train_transform, eval_transform = build_transforms(image_size, mean, std)
    root = Path(data_dir)
    # Download once; the second dataset instance reuses the local files.
    augmented = datasets.CIFAR10(root, train=True, download=True, transform=train_transform)
    validation = datasets.CIFAR10(root, train=True, download=False, transform=eval_transform)
    test = datasets.CIFAR10(root, train=False, download=True, transform=eval_transform)
    val_size = int(len(augmented) * validation_fraction)
    train_size = len(augmented) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_indices = torch.utils.data.random_split(
        range(len(augmented)), [train_size, val_size], generator=generator
    )
    train_subset = Subset(augmented, train_subset.indices)
    validation_subset = Subset(validation, val_indices.indices)
    options = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": False}
    return (
        DataLoader(train_subset, shuffle=True, **options),
        DataLoader(validation_subset, shuffle=False, **options),
        DataLoader(test, shuffle=False, **options),
    )
