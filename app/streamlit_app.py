"""Main Streamlit application for ArSL Sign Language Translator.

Features:
  - Tab 1: Real-time sign-to-text translator
  - Tab 2: Bidirectional conversation (sign + speech-to-text)
  - Tab 3: Sign language dictionary

Usage:
    streamlit run app/streamlit_app.py
"""

import base64
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components

# Page config
st.set_page_config(
    page_title="ArSL Translator",
    page_icon="🤟",
    layout="wide",
)

# Constants
FRAMES_PER_SAMPLE = 30
API_URL = os.getenv("ARSL_API_URL", "http://localhost:8000")
LABELS_PATH = "data/labels.json"
SPEECH_HTML_PATH = "app/components/speech_to_text.html"


@st.cache_data
def load_sign_labels():
    """Load sign labels from JSON file."""
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def encode_frame(frame):
    """Encode a frame as base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode("utf-8")


def send_prediction_request(frames, threshold=0.5, use_ema=True):
    """Send frames to the API server for prediction.

    Returns:
        Prediction dict or None on failure.
    """
    try:
        encoded = [encode_frame(f) for f in frames]
        response = requests.post(
            f"{API_URL}/predict",
            json={
                "frames": encoded,
                "threshold": threshold,
                "use_ema": use_ema,
            },
            timeout=10,
        )
        if response.status_code == 200:
            return response.json()
    except requests.exceptions.RequestException:
        return None
    return None


def check_api_health():
    """Check if the API server is reachable."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        return resp.status_code == 200
    except requests.exceptions.RequestException:
        return False


# ---- Session state initialization ----
if "sentence" not in st.session_state:
    st.session_state.sentence = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
# Rolling frame buffers — each captured frame is appended so the model
# sees a genuine temporal sequence rather than one frame duplicated 30x.
if "translator_frame_buffer" not in st.session_state:
    st.session_state.translator_frame_buffer = []
if "conversation_frame_buffer" not in st.session_state:
    st.session_state.conversation_frame_buffer = []


# ---- Sidebar ----
with st.sidebar:
    st.title("ArSL Translator")
    st.markdown("Arabic Sign Language to Text")
    st.divider()

    # API connection
    api_url = st.text_input("API Server URL", value=API_URL)
    if api_url != API_URL:
        os.environ["ARSL_API_URL"] = api_url

    api_status = check_api_health()
    if api_status:
        st.success("API Connected")
    else:
        st.error("API Disconnected")
        st.caption("Start the API server or update the URL above.")

    st.divider()

    # Settings
    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum confidence to display a prediction.",
    )
    use_ema = st.checkbox("EMA Smoothing", value=True)

    st.divider()
    st.caption("Built for ArSL Capstone Project")


# ---- Main tabs ----
tab1, tab2, tab3 = st.tabs(["Translator", "Conversation", "Dictionary"])


# ==================== TAB 1: TRANSLATOR ====================
with tab1:
    st.header("Sign-to-Text Translator")

    col_cam, col_result = st.columns([2, 1])

    with col_cam:
        st.subheader("Camera Feed")
        if st.button("Reset frame buffer", key="reset_translator"):
            st.session_state.translator_frame_buffer = []
            st.rerun()
        camera_input = st.camera_input(
            "Capture frames one by one to build a 30-frame sign sequence",
            key="translator_camera",
        )

        if camera_input is not None:
            # Decode the captured frame
            file_bytes = np.asarray(bytearray(camera_input.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is not None:
                # Append to rolling buffer and keep the last 30 frames.
                # Each shutter press adds one frame, so after 30 captures
                # the model sees genuine temporal variation.
                st.session_state.translator_frame_buffer.append(frame)
                st.session_state.translator_frame_buffer = (
                    st.session_state.translator_frame_buffer[-FRAMES_PER_SAMPLE:]
                )

                buf = st.session_state.translator_frame_buffer
                buf_len = len(buf)
                st.caption(f"Frame buffer: {buf_len}/{FRAMES_PER_SAMPLE}")

                if api_status and buf_len == FRAMES_PER_SAMPLE:
                    result = send_prediction_request(
                        buf, threshold=threshold, use_ema=use_ema
                    )
                    if result:
                        st.session_state.last_prediction = result
                elif buf_len < FRAMES_PER_SAMPLE:
                    st.info(
                        f"Capture {FRAMES_PER_SAMPLE - buf_len} more frame(s) "
                        "to fill the sequence before predicting."
                    )

    with col_result:
        st.subheader("Prediction")

        pred = st.session_state.last_prediction
        if pred and pred.get("class_id") is not None:
            st.metric("Confidence", f"{pred['confidence']:.1%}")
            st.markdown(f"### {pred.get('arabic', '')}")
            st.markdown(f"**{pred.get('english', '')}**")

            if pred.get("latency_ms"):
                st.caption(f"Latency: {pred['latency_ms']:.0f} ms")

            # Add to sentence
            if st.button("Add to sentence"):
                st.session_state.sentence.append(pred["arabic"])

        elif pred:
            st.info("No sign detected (below threshold)")
        else:
            st.info("Capture a frame to start")

        # Sentence display
        st.divider()
        st.subheader("Sentence")
        if st.session_state.sentence:
            sentence_text = " ".join(st.session_state.sentence)
            st.markdown(f"### {sentence_text}")
            if st.button("Clear sentence"):
                st.session_state.sentence = []
                st.rerun()
        else:
            st.caption("Signs will accumulate here")


# ==================== TAB 2: CONVERSATION ====================
with tab2:
    st.header("Conversation Mode")
    st.caption("Bidirectional communication between deaf and hearing persons")

    col_sign, col_speech = st.columns(2)

    # Left: Sign recognition (deaf person)
    with col_sign:
        st.subheader("Sign Language (Deaf Person)")

        camera_conv = st.camera_input(
            "Sign to the camera",
            key="conversation_camera",
        )

        if camera_conv is not None:
            file_bytes = np.asarray(bytearray(camera_conv.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is not None:
                st.session_state.conversation_frame_buffer.append(frame)
                st.session_state.conversation_frame_buffer = (
                    st.session_state.conversation_frame_buffer[-FRAMES_PER_SAMPLE:]
                )

                buf = st.session_state.conversation_frame_buffer
                buf_len = len(buf)
                st.caption(f"Frame buffer: {buf_len}/{FRAMES_PER_SAMPLE}")

                result = None
                if api_status and buf_len == FRAMES_PER_SAMPLE:
                    result = send_prediction_request(
                        buf, threshold=threshold, use_ema=use_ema
                    )
                elif buf_len < FRAMES_PER_SAMPLE:
                    st.info(f"Capture {FRAMES_PER_SAMPLE - buf_len} more frame(s) to predict.")

                if result and result.get("class_id") is not None:
                    msg = f"{result['arabic']} - {result['english']}"
                    st.success(f"Detected: {msg}")

                    if st.button("Send to chat", key="send_sign"):
                        st.session_state.chat_messages.append({
                            "sender": "Sign",
                            "text": msg,
                            "time": datetime.now().strftime("%H:%M:%S"),
                        })
                        # Keep last 10 messages
                        st.session_state.chat_messages = st.session_state.chat_messages[-10:]
                        st.rerun()

    # Right: Speech-to-text (hearing person)
    with col_speech:
        st.subheader("Speech (Hearing Person)")

        # Load and render the speech-to-text HTML component
        if os.path.exists(SPEECH_HTML_PATH):
            with open(SPEECH_HTML_PATH, "r", encoding="utf-8") as f:
                speech_html = f.read()
            components.html(speech_html, height=250)
        else:
            st.warning("Speech component not found.")

        # Manual text input as fallback
        speech_text = st.text_input(
            "Or type a message:",
            key="manual_speech",
            placeholder="Type here if speech recognition isn't working...",
        )
        if speech_text and st.button("Send message", key="send_speech"):
            st.session_state.chat_messages.append({
                "sender": "Speech",
                "text": speech_text,
                "time": datetime.now().strftime("%H:%M:%S"),
            })
            st.session_state.chat_messages = st.session_state.chat_messages[-10:]
            st.rerun()

    # Chat thread
    st.divider()
    st.subheader("Conversation Thread")

    if st.session_state.chat_messages:
        for msg in st.session_state.chat_messages:
            icon = "🤟" if msg["sender"] == "Sign" else "🎤"
            with st.chat_message(name=msg["sender"], avatar=icon):
                st.markdown(f"**{msg['sender']}** ({msg['time']})")
                st.markdown(msg["text"])

        if st.button("Clear conversation"):
            st.session_state.chat_messages = []
            st.rerun()
    else:
        st.caption("Messages will appear here")


# ==================== TAB 3: DICTIONARY ====================
with tab3:
    st.header("Sign Language Dictionary")
    st.caption("Reference guide for all supported Arabic Sign Language signs")

    labels = load_sign_labels()

    # Group by category
    categories = {}
    for name, info in labels.items():
        if name == "idle":
            continue
        cat = info.get("category", "Other")
        if cat not in categories:
            categories[cat] = []
        categories[cat].append((name, info))

    for category, signs in sorted(categories.items()):
        st.subheader(category)

        cols = st.columns(3)
        for idx, (name, info) in enumerate(signs):
            with cols[idx % 3]:
                st.markdown(f"### {info['arabic']}")
                st.markdown(f"**{info['english']}**")
                st.caption(f"Label: `{name}`")

                # Check for sign image/GIF
                img_path = f"app/assets/sign_dictionary/{name}.png"
                gif_path = f"app/assets/sign_dictionary/{name}.gif"
                if os.path.exists(gif_path):
                    st.image(gif_path, use_container_width=True)
                elif os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)
                else:
                    st.info("Image coming soon")

                st.divider()
