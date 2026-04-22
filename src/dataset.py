"""PyTorch Dataset for pre-extracted sign language features."""

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)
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
        train_augment: If True, apply feature-level augmentation in __getitem__
            (Gaussian noise + temporal frame masking + temporal frame dropout).
            Use ONLY on the train split.
    """

    def __init__(
        self,
        features_dir,
        labels_path="data/labels.json",
        indices=None,
        train_augment=False,
    ):
        self.features_dir = features_dir
        self.labels, self.id_to_name, self.id_to_info = load_labels(labels_path)
        self.train_augment = train_augment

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
        features = np.load(npy_path).astype(np.float32)

        # Ensure correct shape (FRAMES_PER_SAMPLE, feature_dim)
        if len(features) < FRAMES_PER_SAMPLE:
            logger.warning(
                "Sample %s has only %d frames (expected %d); padding by repeating last frame.",
                npy_path, len(features), FRAMES_PER_SAMPLE,
            )
            pad = np.tile(features[-1:], (FRAMES_PER_SAMPLE - len(features), 1))
            features = np.concatenate([features, pad], axis=0)
        elif len(features) > FRAMES_PER_SAMPLE:
            logger.warning(
                "Sample %s has %d frames (expected %d); truncating to first %d.",
                npy_path, len(features), FRAMES_PER_SAMPLE, FRAMES_PER_SAMPLE,
            )
            features = features[:FRAMES_PER_SAMPLE]

        if self.train_augment:
            features = self._augment_features(features)

        features_tensor = torch.from_numpy(features).float()
        label_tensor = torch.LongTensor([class_id])[0]

        return features_tensor, label_tensor

    def _augment_features(self, features):
        """Apply train-time feature-level augmentation.

        Three independent ops, each with their own probability:
          1) Gaussian noise scaled by feature std.
          2) Temporal frame masking — zero ~10-20% of frames.
          3) Temporal frame dropout — drop ~3 frames and pad by repeating neighbors.

        All ops preserve shape (FRAMES_PER_SAMPLE, feature_dim).
        """
        features = features.copy()
        num_frames = features.shape[0]

        # 1) Gaussian noise
        if np.random.rand() < 0.8:
            std = features.std() + 1e-6
            noise = np.random.randn(*features.shape).astype(np.float32) * 0.02 * std
            features = features + noise

        # 2) Temporal frame masking (zero out random frames)
        if np.random.rand() < 0.5:
            n_mask = np.random.randint(
                int(0.10 * num_frames), int(0.20 * num_frames) + 1
            )
            mask_idx = np.random.choice(num_frames, size=n_mask, replace=False)
            features[mask_idx] = 0.0

        # 3) Temporal frame dropout — drop a few frames, repeat neighbors
        if np.random.rand() < 0.5:
            n_drop = np.random.randint(2, 5)  # 2-4 frames
            drop_idx = np.random.choice(num_frames, size=n_drop, replace=False)
            keep_mask = np.ones(num_frames, dtype=bool)
            keep_mask[drop_idx] = False
            kept = features[keep_mask]
            # Re-pad to FRAMES_PER_SAMPLE by repeating the last kept frame
            pad = np.tile(kept[-1:], (num_frames - len(kept), 1))
            features = np.concatenate([kept, pad], axis=0)

        return features

    def get_labels(self):
        """Return list of all class labels for stratified splitting."""
        return [class_id for _, class_id in self.samples]

    def get_class_counts(self):
        """Return dict of class_id -> sample count."""
        counts = {}
        for _, class_id in self.samples:
            counts[class_id] = counts.get(class_id, 0) + 1
        return counts


def get_holdout_split(dataset, test_size=0.15, random_state=42):
    """Carve out a stratified hold-out test set that is never used during training.

    Call this ONCE before any k-fold loop. Pass only the returned
    ``trainval_indices`` into ``get_kfold_splits``; evaluate the final model
    on ``test_indices`` after all hyperparameter decisions are done.

    Args:
        dataset: SignLanguageDataset instance.
        test_size: Fraction of data to reserve for the final test set.
        random_state: Random seed for reproducibility.

    Returns:
        (trainval_indices, test_indices) as lists.
    """
    from sklearn.model_selection import train_test_split

    labels = dataset.get_labels()
    indices = list(range(len(labels)))
    trainval_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    return trainval_indices, test_indices


def get_kfold_splits(dataset, n_splits=5, random_state=42, indices=None):
    """Generate stratified K-fold split indices.

    Args:
        dataset: SignLanguageDataset instance.
        n_splits: Number of folds.
        random_state: Random seed for reproducibility.
        indices: Optional subset of indices to split (e.g., trainval indices
            returned by ``get_holdout_split``). If None, uses all samples.

    Yields:
        (train_indices, val_indices) for each fold.
    """
    labels = dataset.get_labels()

    if indices is None:
        indices = list(range(len(labels)))

    subset_labels = [labels[i] for i in indices]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    dummy_X = np.zeros(len(subset_labels))
    for train_pos, val_pos in skf.split(dummy_X, subset_labels):
        # Map positional indices back to the original dataset indices
        train_idx = [indices[p] for p in train_pos]
        val_idx = [indices[p] for p in val_pos]
        yield train_idx, val_idx
