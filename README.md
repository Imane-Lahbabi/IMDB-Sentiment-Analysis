# Arabic Sign Language (ArSL) to Text Translator

Real-time Arabic Sign Language recognition system that translates sign language to text using a CNN + BiLSTM deep learning pipeline. Includes bidirectional conversation support between deaf and hearing individuals.

## Features

- **Sign-to-Text Translation**: Real-time webcam-based recognition of 15 ArSL signs
- **Bidirectional Conversation**: Split-screen interface for deaf (sign) and hearing (speech) communication
- **Sign Dictionary**: Reference guide for all supported signs
- **Ablation Studies**: Compare ResNet18 vs EfficientNet-B0, BiLSTM vs Transformer, frozen vs fine-tuned CNN
- **Anti-Overfitting Pipeline**: AdamW + label smoothing + train-time feature augmentation + MediaPipe Holistic signer cropping to fight memorization on a small single-signer dataset
- **Live OpenCV Demo**: Standalone real-time predictor (`src/realtime.py`) with Arabic text overlay rendered correctly via arabic-reshaper + python-bidi + Pillow

## Architecture

```
Camera (1280x720) → Frame Sampling (30 frames)
    → MediaPipe Holistic SignerCropper (optional, removes background)
    → Frozen CNN (ResNet18 / EfficientNet-B0)
    → BiLSTM / Transformer Encoder
    → Classification (15 signs + idle)
    → Arabic + English Text Output
```

## Supported Signs

| Arabic | English | Category |
|--------|---------|----------|
| مرحبا | Hello | Greeting |
| مع السلامة | Goodbye | Greeting |
| شكرا | Thank you | Greeting |
| من فضلك | Please | Greeting |
| نعم | Yes | Response |
| لا | No | Response |
| مساعدة | Help | Action |
| ماء | Water | Noun |
| أكل | Eat | Action |
| عائلة | Family | Noun |
| صديق | Friend | Noun |
| أنا | I/Me | Pronoun |
| أنت | You | Pronoun |
| حب | Love | Emotion |
| آسف | Sorry | Greeting |

---

## Setup

### Prerequisites

- Python 3.10+
- Webcam (for data collection and live demo)
- Google Chrome (for speech-to-text feature)
- Google Colab or Kaggle account (for GPU training)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd ArSL-Translator

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Step-by-Step: How to Run the Project

### Step 1: Collect Data

Record sign language samples using the webcam collection script. You need 50-80 samples per sign.

```bash
# List all available signs
python -m src.data_collection --list_labels

# Record samples for a specific sign (e.g., "hello")
python -m src.data_collection --label hello --num_samples 60

# Record another sign
python -m src.data_collection --label thank_you --num_samples 60

# Record the idle (no sign) class
python -m src.data_collection --label idle --num_samples 60
```

**How it works:**
1. The script opens your webcam
2. Press **SPACE** to start recording a sample
3. A 3-second countdown begins, then 30 frames are captured (~1 second)
4. Frames are saved to `data/raw/<label>/<label>_XXX/frame_XX.jpg`
5. Press **'s'** to skip a sample, **'q'** to quit

**Tips:**
- Vary your background between recording sessions
- Change lighting conditions for robustness
- Record all 15 signs + the idle class

### Step 2: Extract CNN Features

Extract features from the recorded frames using a frozen pretrained CNN. This converts raw images into compact feature vectors for fast training.

```bash
# Extract features using ResNet18 (512-dim features)
python -m src.preprocessing --backbone resnet18

# Extract features using EfficientNet-B0 (1280-dim features) for ablation
python -m src.preprocessing --backbone efficientnet

# With data augmentation
python -m src.preprocessing --backbone resnet18 --augment

# With MediaPipe Holistic signer cropping (recommended for small datasets)
python -m src.preprocessing --backbone resnet18 --crop \
    --output_dir data/features_cropped
```

Features are saved as `.npy` files in `data/features/<backbone>/`.

**`--crop` flag (anti-overfitting):** Routes every frame through a MediaPipe Holistic `SignerCropper` that detects the signer's hands+upper body and crops to that region before the CNN. This removes background scarves, walls, and lighting that the model would otherwise memorize. The script reports a fallback rate at the end — if it's > 5%, lower `min_detection_confidence` in `src/cropping.py`. The cropper must also be enabled at inference time (`src/realtime.py --crop`) so the model sees the same distribution it was trained on.

### Step 3: Train the Model

Train the temporal model (BiLSTM or Transformer) on the extracted features using 5-fold cross-validation.

**Option A: Train locally**
```bash
# Train BiLSTM with ResNet18 features (primary experiment)
# Defaults: AdamW weight_decay=1e-4, label_smoothing=0.1, min_delta=0.002,
# train_augment=True (per-epoch feature aug), BiLSTM dropout=0.5
python -m src.train --backbone resnet18 --model_type bilstm --num_epochs 100

# Train on cropped features (after running preprocessing with --crop)
python -m src.train --backbone resnet18 --model_type bilstm \
    --features_dir data/features_cropped/resnet18

# Train Transformer with ResNet18 features (ablation)
python -m src.train --backbone resnet18 --model_type transformer --num_epochs 100

# Train BiLSTM with EfficientNet features (ablation)
python -m src.train --backbone efficientnet --model_type bilstm --num_epochs 100

# Disable train-time feature augmentation (clean baseline for comparison)
python -m src.train --backbone resnet18 --model_type bilstm --no_train_augment

# Custom hyperparameters
python -m src.train --backbone resnet18 --model_type bilstm \
    --num_epochs 150 --batch_size 16 --lr 0.0005 --patience 15 \
    --weight_decay 1e-4 --label_smoothing 0.1 --min_delta 0.002
```

**Anti-overfitting flags (all on by default):**
| Flag | Default | Purpose |
|------|---------|---------|
| `--weight_decay` | `1e-4` | AdamW L2 regularization |
| `--label_smoothing` | `0.1` | Soften CrossEntropyLoss targets |
| `--min_delta` | `0.002` | Early-stopping ignores noisy gains |
| `--train_augment` / `--no_train_augment` | `True` | Per-epoch feature noise + temporal masking + frame dropout |
| `--features_dir` | `data/features/<backbone>` | Point at `data/features_cropped/<backbone>` after running preprocessing with `--crop` |

**Option B: Train on Google Colab (recommended for GPU)**
1. Upload your `data/features/` folder to Google Drive
2. Open `notebooks/02_training.ipynb` in Colab
3. Mount your Drive and update the paths
4. Run all cells

**Monitor training with TensorBoard:**
```bash
tensorboard --logdir runs/
```

Models are saved to `models/best_model_foldX.pth`.

### Step 4: Evaluate the Model

Generate metrics, confusion matrix, and ablation comparisons.

```bash
# Evaluate a specific model
python -m src.evaluate \
    --model_path models/best_model_fold0.pth \
    --backbone resnet18 \
    --model_type bilstm

# Compare all ablation experiments
python -m src.evaluate --compare
```

Results are saved to `results/`:
- `metrics.json` — accuracy, precision, recall, F1
- `confusion_matrix.png` — heatmap visualization
- `training_curves.png` — per-fold accuracy chart
- `ablation_results.json` — experiment comparison

### Step 5: Run the Real-Time Webcam Demo

The simplest way to test the trained model end-to-end. Opens an OpenCV window with your webcam, runs sliding-window prediction, and renders the predicted Arabic text directly on the live feed.

```bash
# Basic real-time demo
python -m src.realtime --model_path models/best_model_fold0.pth

# With cropping (REQUIRED if the model was trained on cropped features)
python -m src.realtime --model_path models/best_model_fold0.pth --crop

# Tune confidence threshold and Arabic font
python -m src.realtime --model_path models/best_model_fold0.pth \
    --threshold 0.5 --font C:/Windows/Fonts/arial.ttf
```

**How it works:**
- Per-frame CNN features are extracted as each webcam frame arrives (no batching → no latency spikes)
- A rolling deque of 30 features is maintained; the BiLSTM runs every 5 new frames (~0.5s updates)
- Arabic text is correctly shaped (`arabic-reshaper` joins letters, `python-bidi` reorders RTL) and rendered with Pillow once per prediction change, then alpha-blitted onto frames as a cached BGRA image

**Controls in the OpenCV window:**
- `q` — quit
- `r` — reset EMA smoother and clear the buffer
- `t` — cycle confidence threshold (0.3 / 0.5 / 0.7)

> **Important:** the `--crop` flag here MUST match the flag used at training time. If you trained on `data/features_cropped`, run real-time with `--crop`. Otherwise the model sees a different distribution at inference time and accuracy collapses.

### Step 6: Run the Inference Server (Optional)

Start the FastAPI server that serves model predictions.

**Option A: Run locally**
```bash
python -m app.api_server \
    --model_path models/best_model_fold0.pth \
    --backbone resnet18 \
    --model_type bilstm \
    --port 8000
```

**Option B: Run on Google Colab with ngrok (recommended)**
```python
# In a Colab notebook:
!pip install fastapi uvicorn pyngrok

!python -m app.api_server \
    --model_path models/best_model_fold0.pth \
    --backbone resnet18 \
    --model_type bilstm \
    --ngrok_token YOUR_NGROK_TOKEN
```

The server exposes:
- `POST /predict` — send frames, get prediction
- `WS /ws/predict` — WebSocket for streaming
- `GET /health` — health check

### Step 7: Launch the Streamlit Web App (Optional)

Start the Streamlit web interface.

```bash
# Set the API URL (use your ngrok URL if running on Colab)
export ARSL_API_URL=http://localhost:8000    # local
# export ARSL_API_URL=https://xxxx.ngrok.io  # Colab

# Launch Streamlit
streamlit run app/streamlit_app.py
```

The app opens in your browser with three tabs:

1. **Translator** — Point your webcam at a sign, capture a frame, and see the prediction (Arabic + English) with confidence. Signs accumulate into a sentence.

2. **Conversation** — Split screen: left side captures signs (deaf person), right side uses speech-to-text via microphone (hearing person). Messages appear in a shared chat thread.

3. **Dictionary** — Browse all 15 supported signs with Arabic/English names and descriptions.

### Step 8: Benchmark Inference Latency

```bash
python -m src.inference \
    --model_path models/best_model_fold0.pth \
    --backbone resnet18 \
    --model_type bilstm \
    --benchmark
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

## Project Structure

```
├── prd.md                          # Product requirements document
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── .gitignore
├── data/
│   ├── labels.json                 # Sign name → class ID mapping
│   ├── raw/                        # Recorded frames (gitignored)
│   └── features/                   # Extracted CNN features (gitignored)
├── src/
│   ├── data_collection.py          # Webcam recording script
│   ├── preprocessing.py            # CNN feature extraction (--augment, --crop)
│   ├── dataset.py                  # PyTorch Dataset + K-fold + train-time feature aug
│   ├── model.py                    # BiLSTM & Transformer classifiers
│   ├── train.py                    # Training: AdamW + label smoothing + 5-fold CV
│   ├── evaluate.py                 # Metrics & ablation analysis
│   ├── inference.py                # End-to-end inference engine (per-frame extraction)
│   ├── realtime.py                 # Live OpenCV webcam demo with Arabic overlay
│   ├── cropping.py                 # MediaPipe Holistic SignerCropper
│   └── utils.py                    # Shared helpers
├── app/
│   ├── streamlit_app.py            # Web interface (3 tabs)
│   ├── api_server.py               # FastAPI inference server
│   └── components/
│       └── speech_to_text.html     # Browser Speech API component
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_training.ipynb
│   └── 03_evaluation.ipynb
├── models/                         # Saved checkpoints (gitignored)
├── results/                        # Metrics, plots, ablation results
└── tests/
    ├── test_preprocessing.py
    ├── test_model.py
    └── test_inference.py
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch, Torchvision |
| CNN Backbone | ResNet18, EfficientNet-B0 |
| Temporal Model | BiLSTM, Transformer Encoder |
| Computer Vision | OpenCV |
| Signer Detection | MediaPipe Holistic (pose + hand landmarks) |
| Arabic Text Rendering | Pillow, arabic-reshaper, python-bidi |
| Live Demo | OpenCV window (`src/realtime.py`) |
| Web Interface | Streamlit (optional) |
| API Server | FastAPI, WebSocket (optional) |
| Speech-to-Text | Browser Web Speech API |
| Training Monitor | TensorBoard |
| GPU Training | Google Colab / Kaggle |
