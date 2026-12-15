"""Manual training and validation loops."""

import csv
import time
from pathlib import Path

import torch
from torch import nn

from .utils import save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def fit(model, train_loader, val_loader, config, device):
    train_cfg = config["training"]
    if train_cfg["epochs"] < 1:
        raise ValueError("training.epochs must be positive")
    criterion = nn.CrossEntropyLoss()
    optimizer_name = train_cfg["optimizer"].lower()
    if optimizer_name not in ("adam", "adamw"):
        raise ValueError("training.optimizer must be 'adam' or 'adamw'")
    optimizer_type = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(
        (p for p in model.parameters() if p.requires_grad),
        lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    model.to(device)
    best_loss = float("inf")
    history = []
    checkpoint_path = Path(config["paths"]["checkpoints"]) / f"{config['model']['name']}_best.pt"
    for epoch in range(1, train_cfg["epochs"] + 1):
        started = time.perf_counter()
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_stats["loss"],
               "train_accuracy": train_stats["accuracy"], "val_loss": val_stats["loss"],
               "val_accuracy": val_stats["accuracy"], "seconds": time.perf_counter() - started}
        history.append(row)
        print("epoch {epoch:02d}/{total} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              "val_accuracy={val_accuracy:.3f} ({seconds:.1f}s)".format(total=train_cfg["epochs"], **row))
        if val_stats["loss"] < best_loss:
            best_loss = val_stats["loss"]
            save_checkpoint(checkpoint_path, model, optimizer, config, epoch, best_loss)
    output = Path(config["paths"]["results"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{config['model']['name']}_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    return history, checkpoint_path
