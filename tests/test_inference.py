"""Tests for inference pipeline components."""

import json
import os
import numpy as np

from src.utils import load_labels, ExponentialMovingAverage

# Resolve labels path relative to project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(PROJECT_ROOT, "data", "labels.json")


class TestLabels:
    def test_load_labels(self):
        """Labels should load correctly from JSON."""
        labels, id_to_name, id_to_info = load_labels(LABELS_PATH)

        assert "hello" in labels
        assert "idle" in labels
        assert labels["hello"]["id"] == 0
        assert labels["hello"]["arabic"] == "مرحبا"
        assert labels["hello"]["english"] == "Hello"

    def test_id_to_name_mapping(self):
        """ID to name mapping should be correct."""
        _, id_to_name, _ = load_labels(LABELS_PATH)

        assert id_to_name[0] == "hello"
        assert id_to_name[15] == "idle"

    def test_all_labels_have_required_fields(self):
        """Each label should have id, arabic, english, and category."""
        labels, _, _ = load_labels(LABELS_PATH)

        for name, info in labels.items():
            assert "id" in info, f"{name} missing 'id'"
            assert "arabic" in info, f"{name} missing 'arabic'"
            assert "english" in info, f"{name} missing 'english'"
            assert "category" in info, f"{name} missing 'category'"

    def test_unique_ids(self):
        """All class IDs should be unique."""
        labels, _, _ = load_labels(LABELS_PATH)
        ids = [info["id"] for info in labels.values()]
        assert len(ids) == len(set(ids)), "Duplicate IDs found"

    def test_contiguous_ids(self):
        """IDs should be contiguous starting from 0."""
        labels, _, _ = load_labels(LABELS_PATH)
        ids = sorted([info["id"] for info in labels.values()])
        expected = list(range(len(ids)))
        assert ids == expected, f"IDs not contiguous: {ids}"


class TestInferencePipeline:
    def test_ema_prediction_format(self):
        """EMA prediction should return (class_id, confidence) tuple."""
        ema = ExponentialMovingAverage(alpha=0.6, num_classes=16)
        probs = np.zeros(16)
        probs[5] = 0.9
        probs[0] = 0.1

        class_id, confidence = ema.get_prediction(probs, threshold=0.5)
        assert class_id == 5
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1

    def test_ema_below_threshold_returns_none(self):
        """Below-threshold predictions should return class_id=None."""
        ema = ExponentialMovingAverage(alpha=0.6, num_classes=16)
        probs = np.ones(16) / 16  # Uniform distribution

        class_id, confidence = ema.get_prediction(probs, threshold=0.5)
        assert class_id is None
