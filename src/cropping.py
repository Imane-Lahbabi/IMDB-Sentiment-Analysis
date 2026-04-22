"""Signer cropping with MediaPipe Tasks API (mediapipe >= 0.10).

Detects the signer's hands + upper body in a frame and returns a tight crop.
Used as a preprocessing step in both feature extraction (training) and
real-time inference, so the CNN sees the signer instead of the background.

Why this matters: with a small dataset collected in the same room/clothing,
the CNN tends to memorize background details. Cropping to the signer kills
that source of overfitting.
"""

import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Model download URLs (MediaPipe CDN)
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Cache model files next to this source file
_MODEL_DIR = Path(__file__).parent.parent / "models" / "mediapipe"


def _ensure_model(url: str, filename: str) -> str:
    """Download model file to cache dir if not already present."""
    _MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = _MODEL_DIR / filename
    if not dest.exists():
        print(f"Downloading MediaPipe model: {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved to {dest}")
    return str(dest)


class SignerCropper:
    """Crops a frame to the signer's upper body using MediaPipe Tasks API.

    On detection failure (no person visible), returns the original frame
    so we never silently drop a sample.

    Args:
        padding: Fraction of bbox width/height to pad around the detected region.
        min_detection_confidence: Detection confidence threshold.
        static_image_mode: Unused (kept for API compatibility); Tasks API always
            runs per-frame in IMAGE mode.
    """

    def __init__(
        self,
        padding=0.15,
        min_detection_confidence=0.5,
        static_image_mode=True,
    ):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self.padding = padding
        self.fallback_count = 0
        self.total_count = 0

        pose_path = _ensure_model(_POSE_MODEL_URL, "pose_landmarker_full.task")
        hand_path = _ensure_model(_HAND_MODEL_URL, "hand_landmarker.task")

        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_path),
            min_pose_detection_confidence=min_detection_confidence,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            min_hand_detection_confidence=min_detection_confidence,
            num_hands=2,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        self._pose = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self._hand = mp_vision.HandLandmarker.create_from_options(hand_opts)

    def _get_landmarks(self, frame_bgr):
        """Return (xs, ys) pixel lists from pose + hand landmarks."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )

        xs, ys = [], []
        pose_result = self._pose.detect(mp_img)
        for lm_list in pose_result.pose_landmarks:
            for lm in lm_list:
                xs.append(lm.x * w)
                ys.append(lm.y * h)

        hand_result = self._hand.detect(mp_img)
        for lm_list in hand_result.hand_landmarks:
            for lm in lm_list:
                xs.append(lm.x * w)
                ys.append(lm.y * h)

        return xs, ys, h, w

    def _bbox_crop(self, frame_bgr, xs, ys, h, w):
        x1f, x2f = min(xs), max(xs)
        y1f, y2f = min(ys), max(ys)
        bw, bh = x2f - x1f, y2f - y1f
        x1 = max(0, int(x1f - bw * self.padding))
        x2 = min(w, int(x2f + bw * self.padding))
        y1 = max(0, int(y1f - bh * self.padding))
        y2 = min(h, int(y2f + bh * self.padding))
        return x1, y1, x2, y2

    def crop(self, frame_bgr):
        """Crop to the signer's hands+upper-body bounding box.

        Args:
            frame_bgr: Input frame (BGR, as from cv2.imread / cv2.VideoCapture).

        Returns:
            Cropped BGR frame, or the original frame if no detection.
        """
        self.total_count += 1
        xs, ys, h, w = self._get_landmarks(frame_bgr)
        if not xs:
            self.fallback_count += 1
            return frame_bgr
        x1, y1, x2, y2 = self._bbox_crop(frame_bgr, xs, ys, h, w)
        if x2 - x1 < 10 or y2 - y1 < 10:
            self.fallback_count += 1
            return frame_bgr
        return frame_bgr[y1:y2, x1:x2]

    def crop_with_bbox(self, frame_bgr):
        """Like crop(), but also returns the (x1, y1, x2, y2) bbox.

        Useful for drawing the detection rectangle on a live preview.
        Returns (cropped_frame, bbox_or_none).
        """
        self.total_count += 1
        xs, ys, h, w = self._get_landmarks(frame_bgr)
        if not xs:
            self.fallback_count += 1
            return frame_bgr, None
        x1, y1, x2, y2 = self._bbox_crop(frame_bgr, xs, ys, h, w)
        if x2 - x1 < 10 or y2 - y1 < 10:
            self.fallback_count += 1
            return frame_bgr, None
        return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    def fallback_rate(self):
        """Fraction of frames where detection failed (returned uncropped)."""
        if self.total_count == 0:
            return 0.0
        return self.fallback_count / self.total_count

    def close(self):
        self._pose.close()
        self._hand.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
