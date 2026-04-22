"""Integration tests for the end-to-end inference pipeline.

These tests run the full path from feature tensor -> model -> result dict
without requiring a real model checkpoint or camera.  They use a randomly
initialised model so they can run in CI with no GPU and no data.
"""

import os
import tempfile

import numpy as np
import pytest
import torch

from src.model import create_model
from src.utils import ExponentialMovingAverage, load_labels

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(PROJECT_ROOT, "data", "labels.json")

NUM_CLASSES = 16
FRAMES = 30
FEATURE_DIM_RESNET = 512
FEATURE_DIM_EFFICIENT = 1280


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_checkpoint(model, tmp_dir, filename="model.pth"):
    """Save a model state dict in the same format used by train.py."""
    path = os.path.join(tmp_dir, filename)
    torch.save({"model_state_dict": model.state_dict()}, path)
    return path


def _fake_result(model, feature_dim, labels_path, threshold=0.5):
    """Run predict_from_features() using a random model + random features.

    Returns the result dict so tests can assert on its structure.
    """
    features = np.random.randn(FRAMES, feature_dim).astype(np.float32)
    feature_tensor = torch.FloatTensor(features).unsqueeze(0)  # (1, 30, dim)

    model.eval()
    with torch.no_grad():
        logits = model(feature_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    labels, id_to_name, id_to_info = load_labels(labels_path)
    ema = ExponentialMovingAverage(alpha=0.6, num_classes=NUM_CLASSES)
    class_id, confidence = ema.get_prediction(probs, threshold=threshold)

    result = {
        "class_id": class_id,
        "confidence": confidence,
        "raw_probs": probs.tolist(),
    }
    if class_id is not None:
        result["sign_name"] = id_to_name[class_id]
        result["arabic"] = id_to_info[class_id]["arabic"]
        result["english"] = id_to_info[class_id]["english"]
    else:
        result["sign_name"] = None
        result["arabic"] = None
        result["english"] = None

    return result


# ---------------------------------------------------------------------------
# Tests: result dict structure
# ---------------------------------------------------------------------------

class TestInferenceResultStructure:
    """The result dict must always have the required keys regardless of prediction outcome."""

    REQUIRED_KEYS = {"class_id", "confidence", "raw_probs", "sign_name", "arabic", "english"}

    def test_bilstm_resnet18_result_keys(self):
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH)
        assert self.REQUIRED_KEYS.issubset(result.keys()), f"Missing keys: {self.REQUIRED_KEYS - result.keys()}"

    def test_transformer_resnet18_result_keys(self):
        model = create_model("transformer", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_bilstm_efficientnet_result_keys(self):
        model = create_model("bilstm", FEATURE_DIM_EFFICIENT, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_EFFICIENT, LABELS_PATH)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_confidence_is_float_in_range(self):
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH)
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_raw_probs_sum_to_one(self):
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH)
        assert len(result["raw_probs"]) == NUM_CLASSES
        assert abs(sum(result["raw_probs"]) - 1.0) < 1e-5

    def test_class_id_none_when_threshold_very_high(self):
        """With threshold=1.0 no prediction can ever fire."""
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH, threshold=1.0)
        assert result["class_id"] is None
        assert result["sign_name"] is None
        assert result["arabic"] is None
        assert result["english"] is None

    def test_class_id_valid_when_threshold_zero(self):
        """With threshold=0.0 a class_id is always returned."""
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        result = _fake_result(model, FEATURE_DIM_RESNET, LABELS_PATH, threshold=0.0)
        assert result["class_id"] is not None
        assert 0 <= result["class_id"] < NUM_CLASSES
        assert result["sign_name"] is not None
        assert result["arabic"] is not None
        assert result["english"] is not None


# ---------------------------------------------------------------------------
# Tests: model checkpoint save/load round-trip
# ---------------------------------------------------------------------------

class TestCheckpointRoundTrip:
    """Verify that a saved checkpoint produces identical output when reloaded."""

    def test_bilstm_checkpoint_deterministic(self):
        model = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
        model.eval()

        features = torch.randn(1, FRAMES, FEATURE_DIM_RESNET)

        with torch.no_grad():
            logits_before = model(features).clone()

        with tempfile.TemporaryDirectory() as tmp:
            path = _make_checkpoint(model, tmp)

            model2 = create_model("bilstm", FEATURE_DIM_RESNET, NUM_CLASSES)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model2.load_state_dict(ckpt["model_state_dict"])
            model2.eval()

            with torch.no_grad():
                logits_after = model2(features)

        assert torch.allclose(logits_before, logits_after), "Checkpoint round-trip changed model output"

    def test_transformer_checkpoint_deterministic(self):
        model = create_model("transformer", FEATURE_DIM_RESNET, NUM_CLASSES)
        model.eval()

        features = torch.randn(1, FRAMES, FEATURE_DIM_RESNET)

        with torch.no_grad():
            logits_before = model(features).clone()

        with tempfile.TemporaryDirectory() as tmp:
            path = _make_checkpoint(model, tmp)

            model2 = create_model("transformer", FEATURE_DIM_RESNET, NUM_CLASSES)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model2.load_state_dict(ckpt["model_state_dict"])
            model2.eval()

            with torch.no_grad():
                logits_after = model2(features)

        assert torch.allclose(logits_before, logits_after)


# ---------------------------------------------------------------------------
# Tests: model output is valid under varied input shapes
# ---------------------------------------------------------------------------

class TestModelForwardPass:
    """Verify forward pass does not raise and produces correct output shape."""

    @pytest.mark.parametrize("model_type,feature_dim", [
        ("bilstm", FEATURE_DIM_RESNET),
        ("bilstm", FEATURE_DIM_EFFICIENT),
        ("transformer", FEATURE_DIM_RESNET),
        ("transformer", FEATURE_DIM_EFFICIENT),
    ])
    def test_output_shape(self, model_type, feature_dim):
        model = create_model(model_type, feature_dim, NUM_CLASSES)
        model.eval()
        x = torch.randn(4, FRAMES, feature_dim)  # batch of 4
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, NUM_CLASSES), f"Expected (4, {NUM_CLASSES}), got {out.shape}"

    @pytest.mark.parametrize("model_type", ["bilstm", "transformer"])
    def test_no_nan_in_output(self, model_type):
        model = create_model(model_type, FEATURE_DIM_RESNET, NUM_CLASSES)
        model.eval()
        x = torch.randn(2, FRAMES, FEATURE_DIM_RESNET)
        with torch.no_grad():
            out = model(x)
        assert not torch.isnan(out).any(), "NaN values detected in model output"

    @pytest.mark.parametrize("model_type", ["bilstm", "transformer"])
    def test_softmax_probabilities_valid(self, model_type):
        model = create_model(model_type, FEATURE_DIM_RESNET, NUM_CLASSES)
        model.eval()
        x = torch.randn(1, FRAMES, FEATURE_DIM_RESNET)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
        assert torch.allclose(probs.sum(dim=1), torch.ones(1), atol=1e-5)
        assert (probs >= 0).all()
