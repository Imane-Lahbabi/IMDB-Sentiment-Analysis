"""Real-time sign language prediction using webcam.

Opens the webcam, extracts CNN features per-frame into a sliding window,
runs the temporal model every few frames, and displays the predicted Arabic
sign overlaid on the live video feed.

Usage:
    python -m src.realtime --model_path models/best_model_fold0.pth
    python -m src.realtime --model_path models/best_model_fold0.pth --threshold 0.3
"""

import argparse
import os
import time
from collections import deque

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

from src.inference import SignLanguageInference

FRAMES_PER_SAMPLE = 30
PREDICT_EVERY = 5  # Run temporal model every N new frames
THRESHOLD_PRESETS = [0.3, 0.5, 0.7]

# Arabic font path (Windows default; override with --font)
DEFAULT_FONT = "C:/Windows/Fonts/arial.ttf"


def load_arabic_font(font_path, size):
    """Load a TrueType font that supports Arabic glyphs."""
    try:
        return ImageFont.truetype(font_path, size)
    except (OSError, IOError):
        print(f"Warning: Could not load font '{font_path}'. Arabic text may not render.")
        return ImageFont.load_default()


def reshape_arabic(text):
    """Reshape Arabic text for correct connected RTL rendering."""
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def render_text_image(text, font, color=(0, 255, 100)):
    """Render Unicode text to a small BGRA image with transparent background.

    Arabic text is reshaped and reordered for correct display.

    Returns:
        (text_bgra, (w, h)) — numpy array and dimensions, or (None, (0,0)) if empty.
    """
    if not text:
        return None, (0, 0)
    # Reshape Arabic so letters connect and flow right-to-left
    display_text = reshape_arabic(text)
    bbox = font.getbbox(display_text)
    w = bbox[2] - bbox[0] + 10
    h = bbox[3] - bbox[1] + 10
    pil_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_img)
    draw.text((-bbox[0] + 5, -bbox[1] + 5), display_text, font=font, fill=(*color, 255))
    bgra = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGBA2BGRA)
    return bgra, (w, h)


def overlay_text_image(frame, text_bgra, position):
    """Overlay a pre-rendered BGRA text image onto a BGR frame."""
    if text_bgra is None:
        return frame
    x, y = position
    h, w = text_bgra.shape[:2]
    fh, fw = frame.shape[:2]

    # Clip to frame bounds
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, fw), min(y + h, fh)
    if x2 <= x1 or y2 <= y1:
        return frame

    tx1, ty1 = x1 - x, y1 - y
    tx2, ty2 = tx1 + (x2 - x1), ty1 + (y2 - y1)

    alpha = text_bgra[ty1:ty2, tx1:tx2, 3:4].astype(np.float32) / 255.0
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    text_rgb = text_bgra[ty1:ty2, tx1:tx2, :3].astype(np.float32)
    frame[y1:y2, x1:x2] = (text_rgb * alpha + roi * (1 - alpha)).astype(np.uint8)
    return frame


def draw_overlay(frame, result, fps, latency_ms, buffer_count, threshold,
                 arabic_cache):
    """Draw prediction results and status info on the frame.

    Args:
        arabic_cache: dict with 'text_img' (pre-rendered BGRA) and 'text' (current text).
    """
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 140), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    if result and result.get("class_id") is not None:
        english = result.get("english", "")
        confidence = result["confidence"]

        # Main Arabic text (pre-rendered, fast blit)
        if arabic_cache.get("text_img") is not None:
            frame = overlay_text_image(frame, arabic_cache["text_img"], (30, 10))

        # English + confidence
        conf_str = f"{english}  -  {confidence:.0%}"
        cv2.putText(
            frame, conf_str, (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
        )

        # Confidence bar
        bar_width = int(confidence * 300)
        color = (0, 255, 0) if confidence >= 0.7 else (0, 255, 255) if confidence >= 0.5 else (0, 0, 255)
        cv2.rectangle(frame, (30, 110), (30 + bar_width, 125), color, -1)
        cv2.rectangle(frame, (30, 110), (330, 125), (150, 150, 150), 1)

    elif buffer_count < FRAMES_PER_SAMPLE:
        progress = int(buffer_count / FRAMES_PER_SAMPLE * 300)
        cv2.putText(
            frame, f"Collecting: {buffer_count}/{FRAMES_PER_SAMPLE}", (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2,
        )
        cv2.rectangle(frame, (30, 70), (30 + progress, 85), (0, 255, 255), -1)
        cv2.rectangle(frame, (30, 70), (330, 85), (150, 150, 150), 1)
    else:
        # No sign — show cached "no sign" text
        if arabic_cache.get("idle_img") is not None:
            frame = overlay_text_image(frame, arabic_cache["idle_img"], (30, 10))
        cv2.putText(
            frame, "No sign detected", (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2,
        )

    # Bottom status bar
    cv2.rectangle(frame, (0, h - 35), (w, h), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Latency: {latency_ms:.0f}ms | Threshold: {threshold:.0%}",
        (15, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
    )
    cv2.putText(
        frame, "q=Quit  r=Reset  t=Threshold",
        (w - 330, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1,
    )

    return frame


def run_realtime(model_path, backbone="resnet18", model_type="bilstm",
                 threshold=0.5, font_path=DEFAULT_FONT, crop=False):
    """Main real-time prediction loop with per-frame CNN extraction."""
    print("Loading model...")
    engine = SignLanguageInference(
        model_path=model_path,
        backbone=backbone,
        model_type=model_type,
        crop=crop,
    )
    print(f"Model loaded on {engine.device}")
    print(f"Backbone: {backbone} | Model: {model_type}")
    print(f"Classes: {engine.num_classes}")
    print(f"SignerCropper: {'ON (MediaPipe Holistic)' if crop else 'OFF'}")
    print()

    # Load Arabic font
    font_large = load_arabic_font(font_path, 52)

    # Pre-render the idle text once (never changes)
    idle_img, _ = render_text_image("لا إشارة", font_large, color=(100, 100, 255))

    # Arabic text cache — only re-render when prediction text changes
    arabic_cache = {"text": None, "text_img": None, "idle_img": idle_img}

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Webcam opened. Starting real-time prediction...")
    print(f"Predicting every {PREDICT_EVERY} frames with sliding window of {FRAMES_PER_SAMPLE}")
    print("Controls: q=Quit, r=Reset EMA, t=Cycle threshold")
    print()

    feature_buffer = deque(maxlen=FRAMES_PER_SAMPLE)
    current_result = None
    latency_ms = 0.0
    threshold_idx = (
        THRESHOLD_PRESETS.index(threshold) if threshold in THRESHOLD_PRESETS else 1
    )
    frame_count = 0
    fps_times = deque(maxlen=30)

    while True:
        loop_start = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Extract CNN features for this single frame
        feat = engine.extract_single_frame_features(frame)
        feature_buffer.append(feat)
        frame_count += 1

        # Run temporal model every PREDICT_EVERY frames once buffer is full
        if len(feature_buffer) >= FRAMES_PER_SAMPLE and frame_count % PREDICT_EVERY == 0:
            pred_start = time.perf_counter()
            current_result = engine.predict_from_feature_sequence(
                feature_buffer, threshold=threshold, use_ema=True,
            )
            latency_ms = (time.perf_counter() - pred_start) * 1000

            # Update Arabic text cache only when prediction changes
            new_arabic = current_result.get("arabic")
            if new_arabic != arabic_cache["text"]:
                arabic_cache["text"] = new_arabic
                if new_arabic:
                    arabic_cache["text_img"], _ = render_text_image(
                        new_arabic, font_large, color=(0, 255, 100),
                    )
                else:
                    arabic_cache["text_img"] = None

            if current_result["class_id"] is not None:
                print(
                    f"  {current_result['arabic']}  "
                    f"({current_result['english']})  "
                    f"[{current_result['confidence']:.0%}]  "
                    f"{latency_ms:.0f}ms"
                )

        # FPS calculation
        loop_time = time.perf_counter() - loop_start
        fps_times.append(loop_time)
        fps = len(fps_times) / max(sum(fps_times), 0.001)

        # Draw overlay (uses cached text images — no PIL conversion per frame)
        display = draw_overlay(
            frame, current_result, fps, latency_ms,
            len(feature_buffer), threshold,
            arabic_cache,
        )

        cv2.imshow("ArSL Real-Time Prediction", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            engine.reset_ema()
            current_result = None
            arabic_cache["text"] = None
            arabic_cache["text_img"] = None
            feature_buffer.clear()
            frame_count = 0
            print("  EMA + buffer reset.")
        elif key == ord("t"):
            threshold_idx = (threshold_idx + 1) % len(THRESHOLD_PRESETS)
            threshold = THRESHOLD_PRESETS[threshold_idx]
            print(f"  Threshold: {threshold:.0%}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="ArSL Real-Time Prediction")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained model checkpoint")
    parser.add_argument("--backbone", type=str, default="resnet18",
                        choices=["resnet18", "efficientnet"])
    parser.add_argument("--model_type", type=str, default="bilstm",
                        choices=["bilstm", "transformer"])
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    parser.add_argument("--font", type=str, default=DEFAULT_FONT,
                        help="Path to Arabic-supporting TTF font")
    parser.add_argument("--crop", action="store_true",
                        help="Use MediaPipe SignerCropper before CNN. Match the "
                             "training preprocessing — ON only if the model was "
                             "trained on cropped features.")
    args = parser.parse_args()

    run_realtime(
        model_path=args.model_path,
        backbone=args.backbone,
        model_type=args.model_type,
        threshold=args.threshold,
        font_path=args.font,
        crop=args.crop,
    )


if __name__ == "__main__":
    main()
