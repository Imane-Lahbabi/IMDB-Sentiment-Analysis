"""PyTorch Dataset for pre-extracted sign language features."""

import os

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold

from src.utils import load_labels

FRAMES_PER_SAMPLE = 30


class SignLanguageDataset(Dataset):
    """Dataset for loading pre-extracted CNN features of sign language samples.

    Each sample is a .npy file of shape (30, feature_dim) representing
    30 frames of CNN features for one sign.

    Args:
        features_dir: Path to features directory (e.g., data/features/resnet18).
        labels_path: Path to labels.json.
        indices: Optional list of sample indices to include (for K-fold splits).
    """

    def __init__(self, features_dir, labels_path="data/labels.json", indices=None):
        self.features_dir = features_dir
        self.labels, self.id_to_name, self.id_to_info = load_labels(labels_path)

        # Discover all samples
        self.samples = []  # List of (npy_path, class_id)
        self._load_samples()

        # Apply index filter for K-fold splits
        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    def _load_samples(self):
        """Scan features directory and build sample list."""
        for label_name in sorted(os.listdir(self.features_dir)):
            label_path = os.path.join(self.features_dir, label_name)
            if not os.path.isdir(label_path):
                continue
            if label_name not in self.labels:
                continue

            class_id = self.labels[label_name]["id"]

            for fname in sorted(os.listdir(label_path)):
                if fname.endswith(".npy"):
                    npy_path = os.path.join(label_path, fname)
                    self.samples.append((npy_path, class_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        npy_path, class_id = self.samples[idx]
        features = np.load(npy_path)

        # Ensure correct shape (FRAMES_PER_SAMPLE, feature_dim)
        if len(features) < FRAMES_PER_SAMPLE:
            # Pad by repeating last frame
            pad = np.tile(features[-1:], (FRAMES_PER_SAMPLE - len(features), 1))
            features = np.concatenate([features, pad], axis=0)
        elif len(features) > FRAMES_PER_SAMPLE:
            features = features[:FRAMES_PER_SAMPLE]

        features_tensor = torch.FloatTensor(features)
        label_tensor = torch.LongTensor([class_id])[0]

        return features_tensor, label_tensor

    def get_labels(self):
        """Return list of all class labels for stratified splitting."""
        return [class_id for _, class_id in self.samples]

    def get_class_counts(self):
        """Return dict of class_id -> sample count."""
        counts = {}
        for _, class_id in self.samples:
            counts[class_id] = counts.get(class_id, 0) + 1
        return counts


def get_kfold_splits(dataset, n_splits=5, random_state=42):
    """Generate stratified K-fold split indices.

    Args:
        dataset: SignLanguageDataset instance.
        n_splits: Number of folds.
        random_state: Random seed for reproducibility.

    Yields:
        (train_indices, val_indices) for each fold.
    """
    labels = dataset.get_labels()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    dummy_X = np.zeros(len(labels))
    for train_idx, val_idx in skf.split(dummy_X, labels):
        yield train_idx.tolist(), val_idx.tolist()
