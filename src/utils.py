import json
import torch
import numpy as np
from torchvision import transforms


def get_device():
    """Return the best available device (CUDA > CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_labels(path="data/labels.json"):
    """Load label mapping from JSON file.

    Returns:
        labels: dict mapping sign name -> {id, arabic, english, category}
        id_to_name: dict mapping class id -> sign name
        id_to_info: dict mapping class id -> {arabic, english, category}
    """
    with open(path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_name = {v["id"]: k for k, v in labels.items()}
    id_to_info = {v["id"]: v for v in labels.values()}
    return labels, id_to_name, id_to_info


def get_transform(augment=False, img_size=224):
    """Return torchvision transforms for frame preprocessing.

    Args:
        augment: If True, apply data augmentation (crop, jitter, rotation).
                 NO horizontal flip (changes sign meaning).
        img_size: Target image size for the CNN input.
    """
    if augment:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])


class ExponentialMovingAverage:
    """Smooths predictions over time using exponential moving average.

    Args:
        alpha: Smoothing factor (0-1). Higher = more weight on recent predictions.
        num_classes: Number of output classes.
    """

    def __init__(self, alpha=0.6, num_classes=16):
        self.alpha = alpha
        self.num_classes = num_classes
        self.ema = np.zeros(num_classes)
        self._initialized = False

    def update(self, probabilities):
        """Update EMA with new prediction probabilities.

        Args:
            probabilities: numpy array of shape (num_classes,)

        Returns:
            Smoothed probabilities.
        """
        if not self._initialized:
            self.ema = probabilities.copy()
            self._initialized = True
        else:
            self.ema = self.alpha * probabilities + (1 - self.alpha) * self.ema
        return self.ema

    def reset(self):
        """Reset the EMA state."""
        self.ema = np.zeros(self.num_classes)
        self._initialized = False

    def get_prediction(self, probabilities, threshold=0.5):
        """Get smoothed prediction with confidence threshold.

        Args:
            probabilities: Raw model output probabilities.
            threshold: Minimum confidence to return a prediction.

        Returns:
            (class_id, confidence) or (None, confidence) if below threshold.
        """
        smoothed = self.update(probabilities)
        class_id = int(np.argmax(smoothed))
        confidence = float(smoothed[class_id])

        if confidence < threshold:
            return None, confidence
        return class_id, confidence
