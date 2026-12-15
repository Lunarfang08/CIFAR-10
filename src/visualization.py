"""Training curves, confusion matrix, and CIFAR-10 image previews."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD


def plot_history(csv_path, output_path):
    values = np.genfromtxt(csv_path, delimiter=",", names=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(values["epoch"], values["train_loss"], label="train")
    axes[0].plot(values["epoch"], values["val_loss"], label="validation")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(values["epoch"], values["train_accuracy"], label="train")
    axes[1].plot(values["epoch"], values["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy"); axes[1].legend()
    fig.tight_layout(); fig.savefig(output_path); plt.close(fig)


def plot_confusion(matrix, output_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CIFAR10_CLASSES,
           yticklabels=CIFAR10_CLASSES, xlabel="Predicted", ylabel="Actual")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(output_path); plt.close(fig)


def plot_per_class_accuracy(values, output_path):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(CIFAR10_CLASSES, values)
    ax.set(ylim=(0, 1), ylabel="Accuracy", title="Test accuracy by class")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout(); fig.savefig(output_path); plt.close(fig)


def plot_prediction_examples(examples, output_path, mean_values=CIFAR10_MEAN, std_values=CIFAR10_STD):
    mean = torch.tensor(mean_values)[:, None, None]
    std = torch.tensor(std_values)[:, None, None]
    correct_examples = [item for item in examples if item[1] == item[2]][:6]
    incorrect_examples = [item for item in examples if item[1] != item[2]][:6]
    selected = correct_examples + incorrect_examples
    figure, axes = plt.subplots(3, 4, figsize=(12, 8))
    for axis, (image, target, prediction, confidence) in zip(axes.flat, selected):
        image = (image * std + mean).permute(1, 2, 0).clamp(0, 1)
        axis.imshow(image)
        axis.set_title(f"true: {CIFAR10_CLASSES[target]}\npred: {CIFAR10_CLASSES[prediction]} ({confidence:.0%})",
                       color="green" if target == prediction else "red", fontsize=9)
        axis.axis("off")
    for axis in list(axes.flat)[len(selected):]:
        axis.axis("off")
    figure.tight_layout(); figure.savefig(output_path); plt.close(figure)


def show_samples(dataset, output_path, mean_values=CIFAR10_MEAN, std_values=CIFAR10_STD):
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    mean = torch.tensor(mean_values)[:, None, None]
    std = torch.tensor(std_values)[:, None, None]
    shown = set()
    for axis in axes.flat:
        for index, (_, label) in enumerate(dataset):
            if label not in shown:
                image, label = dataset[index]
                axis.imshow((image * std + mean).permute(1, 2, 0).clamp(0, 1))
                axis.set_title(CIFAR10_CLASSES[label]); axis.axis("off")
                shown.add(label)
                break
    figure.tight_layout(); figure.savefig(output_path); plt.close(figure)
