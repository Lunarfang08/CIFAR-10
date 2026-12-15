"""Metric aggregation and report serialization."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from .dataset import CIFAR10_CLASSES


def classification_metrics(targets, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(precision), "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=range(10)).tolist(),
        "classification_report": classification_report(
            targets, predictions, labels=range(10), target_names=CIFAR10_CLASSES,
            output_dict=True, zero_division=0,
        ),
        "per_class_accuracy": (np.diag(confusion_matrix(targets, predictions, labels=range(10))) /
                               np.maximum(np.bincount(targets, minlength=10), 1)).tolist(),
    }
