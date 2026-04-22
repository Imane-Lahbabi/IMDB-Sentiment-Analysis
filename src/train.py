"""Training loop with 5-fold stratified cross-validation.

Usage:
    python -m src.train --backbone resnet18 --model_type bilstm
    python -m src.train --backbone efficientnet --model_type transformer --augment
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import SignLanguageDataset, get_holdout_split, get_kfold_splits
from src.model import create_model
from src.utils import get_device

FEATURE_DIMS = {"resnet18": 512, "efficientnet": 1280}


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch.

    Returns:
        (average_loss, accuracy)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for features, labels in dataloader:
        features, labels = features.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model on a dataset.

    Returns:
        (average_loss, accuracy, all_predictions, all_labels)
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for features, labels in dataloader:
        features, labels = features.to(device), labels.to(device)

        outputs = model(features)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * features.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train_fold(
    fold_idx,
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    num_epochs,
    patience,
    save_dir,
    writer,
    min_delta=0.002,
):
    """Train a single fold with early stopping.

    Returns:
        dict with best metrics for this fold.
    """
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # TensorBoard logging
        writer.add_scalars(
            f"fold_{fold_idx}/loss",
            {"train": train_loss, "val": val_loss},
            epoch,
        )
        writer.add_scalars(
            f"fold_{fold_idx}/accuracy",
            {"train": train_acc, "val": val_acc},
            epoch,
        )
        writer.add_scalar(f"fold_{fold_idx}/lr", current_lr, epoch)

        # Early stopping check (with min_delta to ignore noisy gains)
        if val_acc > best_val_acc + min_delta:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            # Save best model
            checkpoint_path = os.path.join(save_dir, f"best_model_fold{fold_idx}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1} (patience={patience})")
            break

    print(f"  Best val accuracy: {best_val_acc:.4f} at epoch {best_epoch + 1}")
    return {"best_val_acc": best_val_acc, "best_epoch": best_epoch}


def run_training(
    backbone="resnet18",
    model_type="bilstm",
    num_epochs=100,
    batch_size=32,
    lr=0.001,
    patience=10,
    n_folds=5,
    save_dir="models",
    features_dir=None,
    weight_decay=1e-4,
    label_smoothing=0.1,
    min_delta=0.002,
    train_augment=True,
):
    """Run full K-fold cross-validation training.

    Args:
        backbone: CNN backbone name ('resnet18' or 'efficientnet').
        model_type: Model type ('bilstm' or 'transformer').
        num_epochs: Maximum epochs per fold.
        batch_size: Training batch size.
        lr: Initial learning rate.
        patience: Early stopping patience.
        n_folds: Number of CV folds.
        save_dir: Directory for saving models and configs.
        features_dir: Override features directory path.
    """
    device = get_device()
    print(f"Device: {device}")
    print(f"Backbone: {backbone} | Model: {model_type}")
    print(f"Epochs: {num_epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"Folds: {n_folds} | Patience: {patience}")
    print(
        f"WeightDecay: {weight_decay} | LabelSmoothing: {label_smoothing} | "
        f"MinDelta: {min_delta} | TrainAugment: {train_augment}"
    )
    print()

    if features_dir is None:
        features_dir = os.path.join("data", "features", backbone)

    feature_dim = FEATURE_DIMS[backbone]

    # Two dataset views: augmented for training, plain for validation.
    # Same files, same indices — augmentation is toggled per Subset below.
    train_dataset = SignLanguageDataset(features_dir, train_augment=train_augment)
    val_dataset = SignLanguageDataset(features_dir, train_augment=False)
    dataset = val_dataset  # for stats and split generation
    num_classes = len(set(dataset.get_labels()))
    print(f"Dataset: {len(dataset)} samples, {num_classes} classes")
    print(f"Class distribution: {dataset.get_class_counts()}")
    print()

    # Carve out a held-out test set BEFORE any k-fold loop.
    # These indices are never used for training or val set selection.
    trainval_indices, test_indices = get_holdout_split(dataset, test_size=0.15, random_state=42)
    print(f"Hold-out split: {len(trainval_indices)} trainval / {len(test_indices)} test")
    print()

    os.makedirs(save_dir, exist_ok=True)

    # Persist the test indices so evaluate.py can load the same hold-out set.
    test_indices_path = os.path.join(save_dir, "test_indices.json")
    with open(test_indices_path, "w") as f:
        json.dump(test_indices, f)

    # TensorBoard writer
    run_name = f"{backbone}_{model_type}_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))

    # Save training config
    config = {
        "backbone": backbone,
        "model_type": model_type,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "patience": patience,
        "n_folds": n_folds,
        "dataset_size": len(dataset),
        "trainval_size": len(trainval_indices),
        "test_size": len(test_indices),
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "min_delta": min_delta,
        "train_augment": train_augment,
        "features_dir": features_dir,
    }
    config_path = os.path.join(save_dir, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # K-fold cross-validation — runs ONLY on the trainval portion.
    fold_results = []

    for fold_idx, (train_indices, val_indices) in enumerate(
        get_kfold_splits(dataset, n_splits=n_folds, indices=trainval_indices)
    ):
        print(f"=== Fold {fold_idx + 1}/{n_folds} ===")
        print(f"  Train: {len(train_indices)} | Val: {len(val_indices)}")

        # Train uses the augmented view; val uses the plain view.
        # Same indices because both datasets enumerate the same files.
        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(val_dataset, val_indices)

        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False, num_workers=0
        )

        # Create fresh model for each fold
        model = create_model(model_type, feature_dim, num_classes)
        model = model.to(device)

        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )

        result = train_fold(
            fold_idx=fold_idx,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            num_epochs=num_epochs,
            patience=patience,
            save_dir=save_dir,
            writer=writer,
            min_delta=min_delta,
        )
        fold_results.append(result)
        print()

    writer.close()

    # Summary
    accs = [r["best_val_acc"] for r in fold_results]
    print("=" * 50)
    print(f"K-Fold Results ({n_folds} folds):")
    for i, r in enumerate(fold_results):
        print(f"  Fold {i + 1}: {r['best_val_acc']:.4f} (epoch {r['best_epoch'] + 1})")
    print(f"  Mean: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print("=" * 50)

    # Save results
    results = {
        "fold_results": fold_results,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "config": config,
    }
    results_path = os.path.join(save_dir, "kfold_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="ArSL Model Training")
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "efficientnet"],
    )
    parser.add_argument(
        "--model_type", type=str, default="bilstm",
        choices=["bilstm", "transformer"],
    )
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--features_dir", type=str, default=None)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--min_delta", type=float, default=0.002)
    parser.add_argument(
        "--train_augment", action="store_true", default=True,
        help="Apply train-time feature augmentation (default: True)",
    )
    parser.add_argument(
        "--no_train_augment", dest="train_augment", action="store_false",
        help="Disable train-time feature augmentation",
    )
    args = parser.parse_args()

    run_training(
        backbone=args.backbone,
        model_type=args.model_type,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        n_folds=args.n_folds,
        save_dir=args.save_dir,
        features_dir=args.features_dir,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        min_delta=args.min_delta,
        train_augment=args.train_augment,
    )


if __name__ == "__main__":
    main()
