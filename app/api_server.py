"""FastAPI inference server for ArSL sign language recognition.

Designed to run on Google Colab with GPU, exposed via ngrok tunnel.

Usage (Colab):
    !pip install fastapi uvicorn pyngrok
    !python -m app.api_server --model_path models/best_model_fold0.pth --ngrok_token YOUR_TOKEN

Usage (local):
    python -m app.api_server --model_path models/best_model_fold0.pth --port 8000
"""

import argparse
import base64
import io
import json
import os
import signal
import sys
import time

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.inference import SignLanguageInference

app = FastAPI(title="ArSL Sign Language API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference engine (initialized at startup)
engine = None


class PredictionRequest(BaseModel):
    frames: list[str]  # List of base64-encoded JPEG frames
    threshold: float = 0.5
    use_ema: bool = True


class PredictionResponse(BaseModel):
    class_id: int | None
    sign_name: str | None
    arabic: str | None
    english: str | None
    confidence: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check server health and model status."""
    return HealthResponse(
        status="ok",
        model_loaded=engine is not None,
        device=str(engine.device) if engine else "none",
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict sign from a sequence of base64-encoded frames."""
    if engine is None:
        return PredictionResponse(
            class_id=None, sign_name=None, arabic=None, english=None,
            confidence=0.0, latency_ms=0.0,
        )
    start = time.perf_counter()

    # Decode frames
    frames = []
    for b64_frame in request.frames:
        img_bytes = base64.b64decode(b64_frame)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is not None:
            frames.append(frame)

    if len(frames) == 0:
        return PredictionResponse(
            class_id=None, sign_name=None, arabic=None, english=None,
            confidence=0.0, latency_ms=0.0,
        )

    result = engine.predict(
        frames, threshold=request.threshold, use_ema=request.use_ema
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    return PredictionResponse(
        class_id=result["class_id"],
        sign_name=result["sign_name"],
        arabic=result["arabic"],
        english=result["english"],
        confidence=result["confidence"],
        latency_ms=round(elapsed_ms, 2),
    )


@app.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    """WebSocket endpoint for streaming predictions.

    Client sends JSON: {"frames": [base64_str, ...], "threshold": 0.5}
    Server responds with prediction JSON.
    """
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)

            frames_b64 = request.get("frames", [])
            threshold = request.get("threshold", 0.5)
            use_ema = request.get("use_ema", True)

            start = time.perf_counter()

            # Decode frames
            frames = []
            for b64_frame in frames_b64:
                img_bytes = base64.b64decode(b64_frame)
                img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if frame is not None:
                    frames.append(frame)

            if len(frames) > 0:
                result = engine.predict(
                    frames, threshold=threshold, use_ema=use_ema
                )
            else:
                result = {
                    "class_id": None, "sign_name": None,
                    "arabic": None, "english": None,
                    "confidence": 0.0, "raw_probs": [],
                }

            elapsed_ms = (time.perf_counter() - start) * 1000
            result["latency_ms"] = round(elapsed_ms, 2)
            result.pop("raw_probs", None)

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        print("Client disconnected")


def setup_ngrok(port, token):
    """Set up ngrok tunnel for Colab access.

    Args:
        port: Local server port.
        token: ngrok auth token.

    Returns:
        Public URL string.
    """
    from pyngrok import ngrok

    ngrok.set_auth_token(token)
    tunnel = ngrok.connect(port)
    public_url = tunnel.public_url
    print(f"\nngrok tunnel active: {public_url}")
    print(f"API endpoint: {public_url}/predict")
    print(f"WebSocket: {public_url.replace('https', 'wss')}/ws/predict")
    print(f"Health: {public_url}/health")
    return public_url


def main():
    global engine

    parser = argparse.ArgumentParser(description="ArSL API Server")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--backbone", type=str, default="resnet18",
        choices=["resnet18", "efficientnet"],
    )
    parser.add_argument(
        "--model_type", type=str, default="bilstm",
        choices=["bilstm", "transformer"],
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ngrok_token", type=str, default=None)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    # Initialize inference engine
    print("Loading model...")
    try:
        engine = SignLanguageInference(
            model_path=args.model_path,
            backbone=args.backbone,
            model_type=args.model_type,
        )
        print(f"Model loaded on {engine.device}")
    except FileNotFoundError:
        print(f"ERROR: Model file not found: {args.model_path}")
        print("Train a model first with:  python -m src.train")
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Failed to load model: {exc}")
        sys.exit(1)

    # Setup ngrok if token provided (for Colab)
    if args.ngrok_token:
        setup_ngrok(args.port, args.ngrok_token)

    # Run server
    print(f"\nStarting server on http://{args.host}:{args.port}")
    print(f"API docs: http://localhost:{args.port}/docs")
    print(f"Health check: http://localhost:{args.port}/health")
    print("Press Ctrl+C to stop.\n")

    # Fix for Windows: use SelectorEventLoop to avoid ProactorEventLoop signal bug
    if sys.platform == "win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
