"""Evaluation module: metrics, confusion matrix, and ablation analysis.

Usage:
    python -m src.evaluate --model_path models/best_model_fold0.pth --backbone resnet18 --model_type bilstm
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset

from src.dataset import SignLanguageDataset, get_holdout_split
from src.model import create_model
from src.train import evaluate as evaluate_model
from src.utils import get_device, load_labels

FEATURE_DIMS = {"resnet18": 512, "efficientnet": 1280}


def compute_metrics(y_true, y_pred, label_names):
    """Compute all classification metrics.

    Returns:
        dict with accuracy, precision, recall, f1, and per-class report.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, target_names=label_names, zero_division=0, output_dict=True
        ),
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, label_names, save_path="results/confusion_matrix.png"):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names,
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Normalized
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names,
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix (Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_training_curves(log_dir, save_path="results/training_curves.png"):
    """Plot training curves from TensorBoard logs.

    Falls back to reading kfold_results.json if TensorBoard events are unavailable.
    """
    results_path = os.path.join("models", "kfold_results.json")
    if not os.path.exists(results_path):
        print("No training results found to plot.")
        return

    with open(results_path) as f:
        results = json.load(f)

    fold_results = results["fold_results"]
    fold_accs = [r["best_val_acc"] for r in fold_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    folds = range(1, len(fold_accs) + 1)
    ax.bar(folds, fold_accs, color="steelblue", alpha=0.8)
    ax.axhline(y=np.mean(fold_accs), color="red", linestyle="--", label=f"Mean: {np.mean(fold_accs):.4f}")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Best Validation Accuracy")
    ax.set_title("K-Fold Cross-Validation Results")
    ax.set_xticks(list(folds))
    ax.legend()
    ax.set_ylim(0, 1)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


def evaluate_full(
    model_path,
    backbone="resnet18",
    model_type="bilstm",
    features_dir=None,
    results_dir="results",
):
    """Run full evaluation on the best model.

    Args:
        model_path: Path to saved model checkpoint.
        backbone: CNN backbone name.
        model_type: Model architecture type.
        features_dir: Path to features directory.
        results_dir: Directory for saving results.
    """
    device = get_device()
    feature_dim = FEATURE_DIMS[backbone]

    if features_dir is None:
        features_dir = os.path.join("data", "features", backbone)

    # Load dataset
    dataset = SignLanguageDataset(features_dir)
    num_classes = len(set(dataset.get_labels()))
    labels_map, id_to_name, _ = load_labels()

    # Get label names in order
    label_names = [id_to_name.get(i, f"class_{i}") for i in range(num_classes)]

    # Create model and load weights
    model = create_model(model_type, feature_dim, num_classes)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Load the true held-out test indices saved by train.py.
    # Fall back to recomputing the same stratified split if the file is missing
    # (e.g., when evaluating a checkpoint from an older run).
    test_indices_path = os.path.join(os.path.dirname(model_path), "test_indices.json")
    if os.path.exists(test_indices_path):
        with open(test_indices_path) as f:
            test_indices = json.load(f)
        print(f"Loaded held-out test indices from {test_indices_path}")
    else:
        print(
            f"WARNING: {test_indices_path} not found. "
            "Recomputing 15% holdout split — make sure this matches the split used during training."
        )
        _, test_indices = get_holdout_split(dataset, test_size=0.15, random_state=42)

    test_subset = Subset(dataset, test_indices)

    criterion = torch.nn.CrossEntropyLoss()
    dataloader = DataLoader(test_subset, batch_size=32, shuffle=False, num_workers=0)

    print(f"Evaluating on held-out test set ({len(test_indices)} samples)...")
    loss, accuracy, all_preds, all_labels = evaluate_model(
        model, dataloader, criterion, device
    )

    print(f"Evaluation Results:")
    print(f"  Loss: {loss:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")

    # Compute detailed metrics
    metrics = compute_metrics(all_labels, all_preds, label_names)
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")

    # Save metrics
    os.makedirs(results_dir, exist_ok=True)
    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")

    # Generate plots
    plot_confusion_matrix(
        all_labels, all_preds, label_names,
        save_path=os.path.join(results_dir, "confusion_matrix.png"),
    )
    plot_training_curves(
        log_dir="runs",
        save_path=os.path.join(results_dir, "training_curves.png"),
    )

    return metrics


def compare_ablations(results_dir="results"):
    """Compare results from multiple ablation experiments.

    Reads all kfold_results.json files from model subdirectories and
    generates a comparison table.
    """
    ablation_results = []

    # Look for results in models directory
    models_dir = "models"
    if not os.path.exists(models_dir):
        print("No models directory found.")
        return

    # Check for the main results file
    main_results = os.path.join(models_dir, "kfold_results.json")
    if os.path.exists(main_results):
        with open(main_results) as f:
            data = json.load(f)
        ablation_results.append({
            "experiment": f"{data['config']['backbone']}_{data['config']['model_type']}",
            "backbone": data["config"]["backbone"],
            "model_type": data["config"]["model_type"],
            "mean_accuracy": data["mean_accuracy"],
            "std_accuracy": data["std_accuracy"],
        })

    if not ablation_results:
        print("No ablation results found.")
        return

    # Save comparison
    comparison_path = os.path.join(results_dir, "ablation_results.json")
    os.makedirs(results_dir, exist_ok=True)
    with open(comparison_path, "w") as f:
        json.dump(ablation_results, f, indent=2)

    print("\nAblation Comparison:")
    print(f"{'Experiment':<30} {'Accuracy':>12} {'Std':>8}")
    print("-" * 52)
    for r in sorted(ablation_results, key=lambda x: -x["mean_accuracy"]):
        print(f"{r['experiment']:<30} {r['mean_accuracy']:>10.4f} {r['std_accuracy']:>8.4f}")

    print(f"\nSaved to {comparison_path}")


def main():
    parser = argparse.ArgumentParser(description="ArSL Model Evaluation")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "efficientnet"],
    )
    parser.add_argument(
        "--model_type", type=str, default="bilstm",
        choices=["bilstm", "transformer"],
    )
    parser.add_argument("--features_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare ablation results instead of evaluating a single model",
    )
    args = parser.parse_args()

    if args.compare:
        compare_ablations(args.results_dir)
        return

    if args.model_path is None:
        parser.error("--model_path is required when not using --compare")

    evaluate_full(
            model_path=args.model_path,
            backbone=args.backbone,
            model_type=args.model_type,
            features_dir=args.features_dir,
            results_dir=args.results_dir,
        )


if __name__ == "__main__":
    main()
