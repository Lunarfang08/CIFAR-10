"""Predict a CIFAR-10 class for one image."""

import argparse

import matplotlib.pyplot as plt
import torch
from PIL import Image

from main import create_model
from src.dataset import (CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, IMAGENET_MEAN,
                         IMAGENET_STD, build_transforms)
from src.utils import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="checkpoints/cnn_best.pt")
    parser.add_argument("--model", choices=("cnn", "resnet18"), default="cnn")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    from src.utils import load_config
    config = load_config(args.config)
    config["model"]["name"] = args.model
    config["model"]["pretrained"] = False
    model = create_model(config)
    load_checkpoint(args.checkpoint, model, "cpu")
    if args.model == "resnet18":
        image_size, mean, std = config["model"].get("resnet_image_size", 96), IMAGENET_MEAN, IMAGENET_STD
    else:
        image_size, mean, std = 32, CIFAR10_MEAN, CIFAR10_STD
    _, evaluation_transform = build_transforms(image_size, mean, std)
    image = Image.open(args.image).convert("RGB")
    tensor = evaluation_transform(image).unsqueeze(0)
    model.eval()
    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1)[0]
    predicted = int(probabilities.argmax())
    print(f"Prediction: {CIFAR10_CLASSES[predicted]} ({probabilities[predicted]:.1%})")
    for name, confidence in zip(CIFAR10_CLASSES, probabilities.tolist()):
        print(f"{name:12s} {confidence:.1%}")
    plt.imshow(image); plt.title(CIFAR10_CLASSES[predicted]); plt.axis("off"); plt.show()


if __name__ == "__main__":
    main()
