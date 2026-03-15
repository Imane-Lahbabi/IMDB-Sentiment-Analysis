"""Tests for preprocessing utilities."""

import numpy as np
import torch

from src.utils import get_transform, ExponentialMovingAverage


class TestTransforms:
    def test_inference_transform_output_shape(self):
        """Inference transform should produce (3, 224, 224) tensor."""
        transform = get_transform(augment=False, img_size=224)
        dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        tensor = transform(dummy_frame)
        assert tensor.shape == (3, 224, 224)

    def test_augment_transform_output_shape(self):
        """Augmented transform should produce (3, 224, 224) tensor."""
        transform = get_transform(augment=True, img_size=224)
        dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        tensor = transform(dummy_frame)
        assert tensor.shape == (3, 224, 224)

    def test_transform_normalization(self):
        """Transform output should be normalized (not in 0-255 range)."""
        transform = get_transform(augment=False)
        dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        tensor = transform(dummy_frame)
        # Normalized values should be roughly in [-3, 3] range
        assert tensor.min() > -5.0
        assert tensor.max() < 5.0


class TestEMA:
    def test_initial_prediction(self):
        """First prediction should match input probabilities."""
        ema = ExponentialMovingAverage(alpha=0.6, num_classes=3)
        probs = np.array([0.1, 0.8, 0.1])
        class_id, confidence = ema.get_prediction(probs, threshold=0.5)
        assert class_id == 1
        assert confidence > 0.5

    def test_smoothing_effect(self):
        """EMA should smooth out sudden changes in predictions."""
        ema = ExponentialMovingAverage(alpha=0.5, num_classes=3)

        # First prediction: class 0
        ema.update(np.array([0.9, 0.05, 0.05]))
        # Second prediction: class 1 (sudden change)
        smoothed = ema.update(np.array([0.05, 0.9, 0.05]))

        # EMA should still partially reflect class 0
        assert smoothed[0] > 0.05  # Not fully switched

    def test_threshold_filtering(self):
        """Predictions below threshold should return None."""
        ema = ExponentialMovingAverage(alpha=0.6, num_classes=3)
        probs = np.array([0.4, 0.3, 0.3])
        class_id, confidence = ema.get_prediction(probs, threshold=0.5)
        assert class_id is None

    def test_reset(self):
        """Reset should clear EMA state."""
        ema = ExponentialMovingAverage(alpha=0.6, num_classes=3)
        ema.update(np.array([0.9, 0.05, 0.05]))
        ema.reset()
        assert not ema._initialized
        assert np.all(ema.ema == 0)
