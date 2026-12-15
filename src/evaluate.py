"""Held-out test evaluation and result artifacts."""

import json
import time
import csv
from pathlib import Path

import torch
from .metrics import classification_metrics
from .utils import load_checkpoint
from .visualization import plot_confusion, plot_per_class_accuracy, plot_prediction_examples
from .dataset import CIFAR10_MEAN, CIFAR10_STD, IMAGENET_MEAN, IMAGENET_STD


def evaluate(model, loader, checkpoint_path, config, device):
    checkpoint = load_checkpoint(checkpoint_path, model, device)
    model.to(device).eval()
    targets, predictions, examples = [], [], []
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if config["model"]["name"] == "resnet18" else (CIFAR10_MEAN, CIFAR10_STD)
    duration = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            started = time.perf_counter()
            logits = model(images)
            duration += time.perf_counter() - started
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
            if len(examples) < 100:
                probs = logits.softmax(1)
                for image, label, scores in zip(images.cpu(), labels, probs.cpu()):
                    examples.append((image, int(label), int(scores.argmax()), float(scores.max())))
    result = classification_metrics(targets, predictions)
    result["inference_ms_per_image"] = duration * 1000 / len(targets)
    result["test_samples"] = len(targets)
    output = Path(config["paths"]["results"]); output.mkdir(parents=True, exist_ok=True)
    name = config["model"]["name"]
    (output / f"{name}_test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot_confusion(result["confusion_matrix"], output / f"{name}_confusion_matrix.png")
    plot_per_class_accuracy(result["per_class_accuracy"], output / f"{name}_per_class_accuracy.png")
    plot_prediction_examples(examples, output / f"{name}_predictions.png", mean, std)
    history_path = output / f"{name}_history.csv"
    epochs, training_seconds = 0, 0.0
    rows = []
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
            epochs = len(rows)
            training_seconds = sum(float(row["seconds"]) for row in rows)
    final_train_accuracy = float(rows[-1]["train_accuracy"]) if history_path.exists() and rows else ""
    best_epoch = checkpoint.get("epoch")
    best_epoch_row = next((row for row in rows if int(row["epoch"]) == best_epoch), None)
    best_val_accuracy = float(best_epoch_row["val_accuracy"]) if best_epoch_row else ""
    comparison_path = output / "comparison.csv"
    existing = {}
    if comparison_path.exists():
        with comparison_path.open(newline="", encoding="utf-8") as file:
            existing = {row["model"]: row for row in csv.DictReader(file)}
    existing[name] = {
        "model": name,
        "architecture": "Custom CNN" if name == "cnn" else "ResNet18",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": f"{training_seconds:.2f}", "epochs": epochs,
        "final_train_accuracy": f"{final_train_accuracy:.6f}" if final_train_accuracy != "" else "",
        "best_validation_accuracy": f"{best_val_accuracy:.6f}" if best_val_accuracy != "" else "",
        "test_accuracy": f"{result['accuracy']:.6f}",
        "precision_macro": f"{result['precision_macro']:.6f}",
        "recall_macro": f"{result['recall_macro']:.6f}", "f1_macro": f"{result['f1_macro']:.6f}",
        "inference_ms_per_image": f"{result['inference_ms_per_image']:.4f}",
    }
    with comparison_path.open("w", newline="", encoding="utf-8") as file:
        fields = ["model", "architecture", "trainable_parameters", "training_seconds", "epochs",
                  "final_train_accuracy", "best_validation_accuracy", "test_accuracy",
                  "precision_macro", "recall_macro", "f1_macro", "inference_ms_per_image"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader(); writer.writerows(existing.values())
    print(f"test accuracy={result['accuracy']:.4f}; macro F1={result['f1_macro']:.4f}; "
          f"latency={result['inference_ms_per_image']:.3f} ms/image")
    return result
