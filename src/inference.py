"""Inference utility for sign language recognition.

Loads a trained model and frozen CNN backbone, accepts raw frames,
extracts features, and returns predictions.

Usage:
    python -m src.inference --model_path models/best_model_fold0.pth --backbone resnet18
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch

from src.model import create_model
from src.preprocessing import get_backbone
from src.utils import ExponentialMovingAverage, get_device, get_transform, load_labels

FRAMES_PER_SAMPLE = 30
FEATURE_DIMS = {"resnet18": 512, "efficientnet": 1280}


class SignLanguageInference:
    """End-to-end inference pipeline for sign language recognition.

    Handles: raw frames -> CNN feature extraction -> temporal model -> prediction.

    Args:
        model_path: Path to trained model checkpoint.
        backbone: CNN backbone name ('resnet18' or 'efficientnet').
        model_type: Temporal model type ('bilstm' or 'transformer').
        labels_path: Path to labels.json.
        ema_alpha: EMA smoothing factor.
        device: Torch device (auto-detected if None).
    """

    def __init__(
        self,
        model_path,
        backbone="resnet18",
        model_type="bilstm",
        labels_path="data/labels.json",
        ema_alpha=0.6,
        device=None,
        crop=False,
    ):
        self.device = device or get_device()
        self.backbone_name = backbone
        self.feature_dim = FEATURE_DIMS[backbone]
        self.labels, self.id_to_name, self.id_to_info = load_labels(labels_path)
        self.num_classes = len(self.labels)

        # Load CNN backbone (frozen)
        self.cnn, _ = get_backbone(backbone, self.device)
        self.transform = get_transform(augment=False)

        # Optional MediaPipe SignerCropper. Streaming mode (static_image_mode=False)
        # is faster and smoother for real-time webcam input.
        self.cropper = None
        if crop:
            from src.cropping import SignerCropper

            self.cropper = SignerCropper(static_image_mode=False)

        # Load temporal model
        self.model = create_model(model_type, self.feature_dim, self.num_classes)
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()

        # EMA smoother
        self.ema = ExponentialMovingAverage(alpha=ema_alpha, num_classes=self.num_classes)

    @torch.no_grad()
    def extract_features(self, frames):
        """Extract CNN features from a list of frames.

        Args:
            frames: List of numpy arrays (H, W, 3) in BGR format, or
                    numpy array of shape (N, H, W, 3).

        Returns:
            Tensor of shape (1, num_frames, feature_dim).
        """
        tensors = []
        for frame in frames:
            if frame.shape[2] == 3 and frame.dtype == np.uint8:
                if self.cropper is not None:
                    frame = self.cropper.crop(frame)  # crop while still BGR
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = self.transform(frame)
            tensors.append(tensor)

        # Pad to FRAMES_PER_SAMPLE
        while len(tensors) < FRAMES_PER_SAMPLE:
            tensors.append(tensors[-1])
        tensors = tensors[:FRAMES_PER_SAMPLE]

        batch = torch.stack(tensors).to(self.device)
        features = self.cnn(batch).cpu()

        return features.unsqueeze(0)  # (1, 30, feature_dim)

    @torch.no_grad()
    def predict(self, frames, threshold=0.5, use_ema=True):
        """Predict sign from a sequence of frames.

        Args:
            frames: List of numpy arrays (BGR format) or (N, H, W, 3) array.
            threshold: Confidence threshold for returning a prediction.
            use_ema: Whether to apply EMA smoothing.

        Returns:
            dict with keys: class_id, sign_name, arabic, english, confidence, raw_probs
            Returns class_id=None if below threshold.
        """
        features = self.extract_features(frames).to(self.device)
        logits = self.model(features)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        if use_ema:
            class_id, confidence = self.ema.get_prediction(probs, threshold)
        else:
            class_id = int(np.argmax(probs))
            confidence = float(probs[class_id])
            if confidence < threshold:
                class_id = None

        result = {
            "class_id": class_id,
            "confidence": confidence,
            "raw_probs": probs.tolist(),
        }

        if class_id is not None:
            info = self.id_to_info[class_id]
            result["sign_name"] = self.id_to_name[class_id]
            result["arabic"] = info["arabic"]
            result["english"] = info["english"]
        else:
            result["sign_name"] = None
            result["arabic"] = None
            result["english"] = None

        return result

    @torch.no_grad()
    def predict_from_features(self, features_np, threshold=0.5, use_ema=True):
        """Predict from pre-extracted features (skip CNN step).

        Args:
            features_np: numpy array of shape (30, feature_dim).
            threshold: Confidence threshold.
            use_ema: Whether to apply EMA smoothing.

        Returns:
            Same dict format as predict().
        """
        features = torch.FloatTensor(features_np).unsqueeze(0).to(self.device)
        logits = self.model(features)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        if use_ema:
            class_id, confidence = self.ema.get_prediction(probs, threshold)
        else:
            class_id = int(np.argmax(probs))
            confidence = float(probs[class_id])
            if confidence < threshold:
                class_id = None

        result = {
            "class_id": class_id,
            "confidence": confidence,
            "raw_probs": probs.tolist(),
        }

        if class_id is not None:
            info = self.id_to_info[class_id]
            result["sign_name"] = self.id_to_name[class_id]
            result["arabic"] = info["arabic"]
            result["english"] = info["english"]
        else:
            result["sign_name"] = None
            result["arabic"] = None
            result["english"] = None

        return result

    @torch.no_grad()
    def extract_single_frame_features(self, frame):
        """Extract CNN features from a single BGR frame.

        Args:
            frame: numpy array (H, W, 3) in BGR format.

        Returns:
            numpy array of shape (feature_dim,).
        """
        if self.cropper is not None:
            frame = self.cropper.crop(frame)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self.transform(frame_rgb).unsqueeze(0).to(self.device)
        features = self.cnn(tensor).cpu().numpy()[0]
        return features

    @torch.no_grad()
    def predict_from_feature_sequence(self, feature_list, threshold=0.5, use_ema=True):
        """Predict from a list/deque of per-frame feature vectors.

        Args:
            feature_list: Iterable of numpy arrays, each shape (feature_dim,).
                          Must have at least 1 element; padded to 30 if shorter.
            threshold: Confidence threshold.
            use_ema: Whether to apply EMA smoothing.

        Returns:
            Same dict format as predict().
        """
        features = np.stack(list(feature_list))

        # Pad to FRAMES_PER_SAMPLE if needed
        if len(features) < FRAMES_PER_SAMPLE:
            pad = np.tile(features[-1:], (FRAMES_PER_SAMPLE - len(features), 1))
            features = np.concatenate([features, pad], axis=0)
        elif len(features) > FRAMES_PER_SAMPLE:
            features = features[:FRAMES_PER_SAMPLE]

        return self.predict_from_features(features, threshold=threshold, use_ema=use_ema)

    def reset_ema(self):
        """Reset the EMA smoother."""
        self.ema.reset()

    def benchmark(self, num_runs=50):
        """Benchmark inference latency with dummy data.

        Returns:
            dict with mean_ms and std_ms.
        """
        dummy_features = np.random.randn(FRAMES_PER_SAMPLE, self.feature_dim).astype(np.float32)

        # Warmup
        for _ in range(5):
            self.predict_from_features(dummy_features, use_ema=False)

        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.predict_from_features(dummy_features, use_ema=False)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        return {
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
        }


def main():
    parser = argparse.ArgumentParser(description="ArSL Inference")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "efficientnet"],
    )
    parser.add_argument(
        "--model_type", type=str, default="bilstm",
        choices=["bilstm", "transformer"],
    )
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark")
    args = parser.parse_args()

    engine = SignLanguageInference(
        model_path=args.model_path,
        backbone=args.backbone,
        model_type=args.model_type,
    )

    if args.benchmark:
        results = engine.benchmark()
        print(f"Inference Latency (features only):")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std:  {results['std_ms']:.2f} ms")
        print(f"  Min:  {results['min_ms']:.2f} ms")
        print(f"  Max:  {results['max_ms']:.2f} ms")
    else:
        print("Inference engine loaded. Use predict() or predict_from_features().")


if __name__ == "__main__":
    main()
