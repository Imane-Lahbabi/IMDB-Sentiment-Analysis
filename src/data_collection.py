"""Webcam data collection script for Arabic Sign Language signs.

Usage:
    python -m src.data_collection --label hello --num_samples 50
    python -m src.data_collection --label hello --num_samples 50 --output_dir data/raw
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

from src.utils import load_labels

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAMES_PER_SAMPLE = 30
COUNTDOWN_SECONDS = 3
FPS = 30


def create_output_dir(output_dir, label):
    """Create output directory for a given label."""
    label_dir = os.path.join(output_dir, label)
    os.makedirs(label_dir, exist_ok=True)
    return label_dir


def get_next_sample_index(label_dir, label):
    """Find the next available sample index for a label."""
    existing = [
        d for d in os.listdir(label_dir)
        if os.path.isdir(os.path.join(label_dir, d))
    ] if os.path.exists(label_dir) else []

    if not existing:
        return 0

    indices = []
    for d in existing:
        parts = d.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            indices.append(int(parts[1]))

    return max(indices) + 1 if indices else 0


def show_countdown(cap, label, seconds=COUNTDOWN_SECONDS):
    """Display a countdown on the webcam feed before recording."""
    start_time = time.time()
    while True:
        elapsed = time.time() - start_time
        remaining = seconds - int(elapsed)

        if remaining <= 0:
            break

        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        cv2.putText(
            display,
            f"Sign: {label}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
        )
        cv2.putText(
            display,
            f"Starting in {remaining}...",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            display,
            "Get ready to sign!",
            (50, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )
        cv2.imshow("ArSL Data Collection", display)
        cv2.waitKey(1)


def record_sample(cap, label, sample_dir):
    """Record a single sample of FRAMES_PER_SAMPLE frames.

    Args:
        cap: OpenCV VideoCapture object.
        label: Sign label string.
        sample_dir: Directory to save frames.

    Returns:
        True if recording was successful, False otherwise.
    """
    os.makedirs(sample_dir, exist_ok=True)
    frames = []

    for i in range(FRAMES_PER_SAMPLE):
        ret, frame = cap.read()
        if not ret:
            print(f"Error: Failed to capture frame {i}")
            return False

        frames.append(frame)

        display = frame.copy()
        cv2.putText(
            display,
            f"RECORDING: {label}",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.putText(
            display,
            f"Frame {i + 1}/{FRAMES_PER_SAMPLE}",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        # Progress bar
        progress = int((i + 1) / FRAMES_PER_SAMPLE * 400)
        cv2.rectangle(display, (50, 130), (450, 150), (100, 100, 100), -1)
        cv2.rectangle(display, (50, 130), (50 + progress, 150), (0, 255, 0), -1)

        cv2.imshow("ArSL Data Collection", display)
        cv2.waitKey(1)

    # Save frames
    for i, frame in enumerate(frames):
        path = os.path.join(sample_dir, f"frame_{i:02d}.jpg")
        cv2.imwrite(path, frame)

    return True


def collect_data(label, num_samples, output_dir="data/raw"):
    """Main data collection loop.

    Args:
        label: Sign label to record.
        num_samples: Number of samples to record.
        output_dir: Root directory for saving data.
    """
    label_dir = create_output_dir(output_dir, label)
    start_idx = get_next_sample_index(label_dir, label)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print(f"Recording {num_samples} samples of '{label}'")
    print(f"Starting from index {start_idx}")
    print("Press 'q' to quit, 's' to skip current sample, SPACE to start recording")
    print()

    recorded = 0

    for i in range(num_samples):
        sample_idx = start_idx + i
        sample_dir = os.path.join(label_dir, f"{label}_{sample_idx:03d}")

        # Wait for user to press SPACE to start
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            cv2.putText(
                display,
                f"Sample {recorded + 1}/{num_samples} | Label: {label}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                display,
                "Press SPACE to record, 'q' to quit, 's' to skip",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (200, 200, 200),
                2,
            )
            cv2.imshow("ArSL Data Collection", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print(f"\nQuit. Recorded {recorded}/{num_samples} samples.")
                cap.release()
                cv2.destroyAllWindows()
                return
            elif key == ord("s"):
                print(f"  Skipped sample {sample_idx}")
                break
            elif key == ord(" "):
                # Countdown then record
                show_countdown(cap, label)
                success = record_sample(cap, label, sample_dir)
                if success:
                    recorded += 1
                    print(f"  Saved sample {sample_idx} ({recorded}/{num_samples})")
                else:
                    print(f"  Failed to record sample {sample_idx}")
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone! Recorded {recorded} samples of '{label}' in {label_dir}")


def main():
    parser = argparse.ArgumentParser(description="ArSL Data Collection")
    parser.add_argument(
        "--label", type=str, default=None,
        help="Sign label to record (e.g., 'hello', 'thank_you')",
    )
    parser.add_argument(
        "--num_samples", type=int, default=50,
        help="Number of samples to record (default: 50)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/raw",
        help="Output directory (default: data/raw)",
    )
    parser.add_argument(
        "--list_labels", action="store_true",
        help="List all available labels and exit",
    )
    args = parser.parse_args()

    if args.list_labels:
        # Force UTF-8 output for Arabic characters on Windows
        sys.stdout.reconfigure(encoding="utf-8")
        labels, _, _ = load_labels()
        print("Available labels:")
        for name, info in labels.items():
            print(f"  {name}: {info['arabic']} ({info['english']})")
        return

    if args.label is None:
        parser.error("--label is required when not using --list_labels")

    # Validate label
    labels, _, _ = load_labels()
    if args.label not in labels:
        print(f"Error: Unknown label '{args.label}'.")
        print(f"Available labels: {', '.join(labels.keys())}")
        return

    collect_data(args.label, args.num_samples, args.output_dir)


if __name__ == "__main__":
    main()
