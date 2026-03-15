# Arabic Sign Language (ArSL) to Text Translator

Real-time Arabic Sign Language recognition system that translates sign language to text using a CNN + BiLSTM deep learning pipeline. Includes bidirectional conversation support between deaf and hearing individuals.

## Features

- **Sign-to-Text Translation**: Real-time webcam-based recognition of 15 ArSL signs
- **Bidirectional Conversation**: Split-screen interface for deaf (sign) and hearing (speech) communication
- **Sign Dictionary**: Reference guide for all supported signs
- **Ablation Studies**: Compare ResNet18 vs EfficientNet-B0, BiLSTM vs Transformer, frozen vs fine-tuned CNN

## Architecture

```
Camera (1280x720) → Frame Sampling (30 frames)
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
```

Features are saved as `.npy` files in `data/features/<backbone>/`.

### Step 3: Train the Model

Train the temporal model (BiLSTM or Transformer) on the extracted features using 5-fold cross-validation.

**Option A: Train locally**
```bash
# Train BiLSTM with ResNet18 features (primary experiment)
python -m src.train --backbone resnet18 --model_type bilstm --num_epochs 100

# Train Transformer with ResNet18 features (ablation)
python -m src.train --backbone resnet18 --model_type transformer --num_epochs 100

# Train BiLSTM with EfficientNet features (ablation)
python -m src.train --backbone efficientnet --model_type bilstm --num_epochs 100

# Custom hyperparameters
python -m src.train --backbone resnet18 --model_type bilstm \
    --num_epochs 150 --batch_size 16 --lr 0.0005 --patience 15
```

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

### Step 5: Run the Inference Server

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

### Step 6: Launch the Web App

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

### Step 7: Benchmark Inference Latency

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
│   ├── preprocessing.py            # CNN feature extraction
│   ├── dataset.py                  # PyTorch Dataset + K-fold splits
│   ├── model.py                    # BiLSTM & Transformer classifiers
│   ├── train.py                    # Training with 5-fold CV
│   ├── evaluate.py                 # Metrics & ablation analysis
│   ├── inference.py                # End-to-end inference engine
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
| Web Interface | Streamlit |
| API Server | FastAPI, WebSocket |
| Speech-to-Text | Browser Web Speech API |
| Training Monitor | TensorBoard |
| GPU Training | Google Colab / Kaggle |
