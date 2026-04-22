"""Feature extraction pipeline for ArSL sign language data.

Loads raw frames, applies transforms, extracts CNN features, and saves as .npy files.

Usage:
    python -m src.preprocessing --backbone resnet18
    python -m src.preprocessing --backbone efficientnet --augment
"""

import argparse
import os

import cv2
import numpy as np
import torch
from torchvision import models
from tqdm import tqdm

from src.utils import get_device, get_transform, load_labels

FRAMES_PER_SAMPLE = 30


def get_backbone(backbone_name, device):
    """Load a pretrained CNN backbone with the classification head removed.

    Args:
        backbone_name: 'resnet18' or 'efficientnet'
        device: torch device

    Returns:
        model: Feature extractor model (eval mode, frozen).
        feature_dim: Dimension of the output feature vector.
    """
    if backbone_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_dim = model.fc.in_features  # 512
        model.fc = torch.nn.Identity()
    elif backbone_name == "efficientnet":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        feature_dim = model.classifier[1].in_features  # 1280
        model.classifier = torch.nn.Identity()
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    model = model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    return model, feature_dim


def load_sample_frames(sample_dir, transform, cropper=None):
    """Load and transform frames from a sample directory.

    Args:
        sample_dir: Path to directory containing frame_XX.jpg files.
        transform: Torchvision transform to apply.
        cropper: Optional SignerCropper instance applied BEFORE transform()
            so the CNN sees the signer instead of the background.

    Returns:
        Tensor of shape (num_frames, 3, H, W) or None if loading fails.
    """
    frame_files = sorted(
        [f for f in os.listdir(sample_dir) if f.startswith("frame_") and f.endswith(".jpg")]
    )

    if len(frame_files) == 0:
        return None

    frames = []
    for fname in frame_files[:FRAMES_PER_SAMPLE]:
        path = os.path.join(sample_dir, fname)
        frame = cv2.imread(path)
        if frame is None:
            continue
        if cropper is not None:
            frame = cropper.crop(frame)  # crop BEFORE color conversion + transform
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = transform(frame)
        frames.append(tensor)

    if len(frames) == 0:
        return None

    # Pad to FRAMES_PER_SAMPLE if needed
    while len(frames) < FRAMES_PER_SAMPLE:
        frames.append(frames[-1])

    return torch.stack(frames[:FRAMES_PER_SAMPLE])


@torch.no_grad()
def extract_features_batch(model, frames_tensor, device, batch_size=16):
    """Extract CNN features from a batch of frames.

    Args:
        model: CNN feature extractor.
        frames_tensor: Tensor of shape (num_frames, 3, H, W).
        device: torch device.
        batch_size: Batch size for feature extraction.

    Returns:
        numpy array of shape (num_frames, feature_dim).
    """
    frames_tensor = frames_tensor.to(device)
    features = []

    for i in range(0, len(frames_tensor), batch_size):
        batch = frames_tensor[i : i + batch_size]
        feat = model(batch)
        features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0)


def extract_all_features(
    raw_dir="data/raw",
    output_dir="data/features",
    backbone_name="resnet18",
    augment=False,
    crop=False,
):
    """Extract features from all collected samples.

    Args:
        raw_dir: Root directory of raw frame data.
        output_dir: Root directory for saving extracted features.
        backbone_name: CNN backbone to use.
        augment: Whether to apply data augmentation.
        crop: If True, run frames through MediaPipe Holistic SignerCropper
            before the CNN. Removes background, helps reduce overfitting.
    """
    device = get_device()
    print(f"Using device: {device}")

    model, feature_dim = get_backbone(backbone_name, device)
    print(f"Loaded {backbone_name} (feature_dim={feature_dim})")

    transform = get_transform(augment=augment)
    backbone_dir = os.path.join(output_dir, backbone_name)
    os.makedirs(backbone_dir, exist_ok=True)

    cropper = None
    if crop:
        from src.cropping import SignerCropper

        cropper = SignerCropper(static_image_mode=True)
        print("SignerCropper enabled (MediaPipe Holistic, static_image_mode=True)")

    labels, _, _ = load_labels()
    total_extracted = 0

    try:
        for label_name in sorted(os.listdir(raw_dir)):
            label_path = os.path.join(raw_dir, label_name)
            if not os.path.isdir(label_path):
                continue
            if label_name not in labels:
                print(f"Warning: Skipping unknown label '{label_name}'")
                continue

            # Create output directory for this label
            label_output = os.path.join(backbone_dir, label_name)
            os.makedirs(label_output, exist_ok=True)

            sample_dirs = sorted([
                d for d in os.listdir(label_path)
                if os.path.isdir(os.path.join(label_path, d))
            ])

            print(f"\nProcessing '{label_name}': {len(sample_dirs)} samples")

            for sample_name in tqdm(sample_dirs, desc=f"  {label_name}"):
                sample_path = os.path.join(label_path, sample_name)
                output_path = os.path.join(label_output, f"{sample_name}.npy")

                # Skip if already extracted (unless we're augmenting or cropping,
                # in which case we want fresh outputs).
                if os.path.exists(output_path) and not augment and not crop:
                    total_extracted += 1
                    continue

                frames = load_sample_frames(sample_path, transform, cropper=cropper)
                if frames is None:
                    print(f"  Warning: Failed to load frames from {sample_path}")
                    continue

                features = extract_features_batch(model, frames, device)
                np.save(output_path, features)
                total_extracted += 1
    finally:
        if cropper is not None:
            fallback = cropper.fallback_rate()
            print(
                f"\nSignerCropper fallback rate: {fallback:.2%} "
                f"({cropper.fallback_count}/{cropper.total_count} frames uncropped)"
            )
            if fallback > 0.05:
                print(
                    f"WARNING: fallback rate {fallback:.2%} exceeds 5%. "
                    "Check lighting or signer framing — many frames were processed without cropping."
                )
            cropper.close()

    print(f"\nDone! Extracted features for {total_extracted} samples")
    print(f"Saved to: {backbone_dir}")
    print(f"Feature shape per sample: ({FRAMES_PER_SAMPLE}, {feature_dim})")


def main():
    parser = argparse.ArgumentParser(description="ArSL Feature Extraction")
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "efficientnet"],
        help="CNN backbone (default: resnet18)",
    )
    parser.add_argument(
        "--augment", action="store_true",
        help="Apply data augmentation during feature extraction",
    )
    parser.add_argument(
        "--crop", action="store_true",
        help="Run frames through MediaPipe Holistic SignerCropper before CNN",
    )
    parser.add_argument(
        "--raw_dir", type=str, default="data/raw",
        help="Raw data directory (default: data/raw)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/features",
        help="Output directory (default: data/features)",
    )
    args = parser.parse_args()

    extract_all_features(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        backbone_name=args.backbone,
        augment=args.augment,
        crop=args.crop,
    )


if __name__ == "__main__":
    main()
