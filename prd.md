# Product Requirements Document (PRD)
# Arabic Sign Language (ArSL) to Text Translator

## 1. Project Overview

### 1.1 Problem Statement
Deaf and hard-of-hearing individuals who use Arabic Sign Language (ArSL) face significant communication barriers when interacting with hearing people who do not understand sign language. There is no widely available real-time tool to bridge this gap for ArSL specifically.

### 1.2 Solution
A real-time Arabic Sign Language to Text translator that uses a webcam to recognize word/phrase-level signs and converts them to Arabic and English text. The system also supports bidirectional communication by providing speech-to-text for hearing users, enabling natural conversation between deaf and hearing individuals.

### 1.3 Goals
- Recognize 10-15 ArSL word/phrase-level signs in real-time via webcam
- Achieve 70%+ classification accuracy
- Provide a web-based interface for bidirectional deaf-hearing communication
- Include a sign language dictionary as a reference guide
- Complete within a 3-week timeline

### 1.4 Target Users
- Deaf or hard-of-hearing individuals who use ArSL
- Hearing individuals communicating with ArSL users
- Researchers and students in sign language recognition

---

## 2. System Architecture

### 2.1 Pipeline Overview
```
Camera Input (1280x720)
       |
Frame Sampling (30 frames per sign, ~1 second)
       |
Pretrained CNN Feature Extractor (ResNet18 / EfficientNet-B0, frozen)
       |
Temporal Sequence Model (BiLSTM / Transformer Encoder)
       |
Classification Layer (10-15 signs + idle class)
       |
Arabic + English Text Output
       |
Real-time Streamlit Web Interface
```

### 2.2 Component Breakdown

**Data Collection Module**
- Python script using OpenCV to capture webcam video
- Records 30-frame clips at 1280x720 resolution
- Displays countdown timer and sign label prompts
- Saves raw video frames organized by label

**Feature Extraction**
- Pretrained CNN (ResNet18 or EfficientNet-B0) used as a frozen feature extractor
- Extract features once per frame, save to `.npy` files for fast training iteration
- Per-frame feature extraction at inference time for low-latency sliding window prediction
- No horizontal flip augmentation (flipping changes sign meaning)

**Signer Cropping (`src/cropping.py`)**
- `SignerCropper` wraps MediaPipe Holistic (pose + left hand + right hand landmarks)
- Detects the signer's hands+upper-body bounding box per frame and crops to it before the CNN
- Removes background (scarves, walls, lighting) so the CNN cannot memorize scene details — the dominant source of overfitting on a small single-signer dataset
- Used in both training (`src/preprocessing.py --crop`) and inference (`src/realtime.py --crop`, `src/inference.py`) so the train and test distributions match
- Falls back to the uncropped frame on detection failure (no samples are silently dropped)

**Temporal Model**
- Primary: Bidirectional LSTM processes the sequence of CNN features across 30 frames
- Ablation: PyTorch `nn.TransformerEncoder` as an alternative temporal model
- Output: classification over 10-15 sign classes + 1 idle class

**Real-Time Prediction (`src/realtime.py`)**
- OpenCV-based live webcam interface with Arabic text overlay
- Per-frame CNN feature extraction spread across time (not batched) for smooth video
- Sliding window of 30 features with prediction every 5 new frames (~0.5s updates)
- Arabic text rendered correctly via arabic-reshaper + python-bidi + Pillow
- Pre-rendered text images cached and alpha-blitted for zero PIL overhead per frame
- EMA smoothing, adjustable confidence threshold, FPS/latency display

**Inference Server (Optional)**
- FastAPI application running on Google Colab
- Exposed to the internet via ngrok tunnel
- Receives frame features, runs model inference, returns predictions
- Alternative to local real-time inference for GPU acceleration

**Web Interface**
- Streamlit application running locally
- Split-screen layout for bidirectional communication
- Custom HTML component for Browser Web Speech API integration

---

## 3. Dataset

### 3.1 Collection Strategy
- **Recording tool**: Custom Python script with OpenCV
- **Resolution**: 1280x720
- **Frames per sample**: 30 frames (~1 second of signing at 30 FPS)
- **Signs**: 10-15 common ArSL words/phrases + 1 idle/neutral class
- **Samples per sign**: 50-80 clips
- **Total dataset size**: ~600-1,280 video clips
- **Signer**: Single signer (project author)
- **Conditions**: Varied backgrounds and lighting across recording sessions

### 3.2 Suggested Sign List (to be finalized by author)
| # | Arabic | English | Category |
|---|--------|---------|----------|
| 1 | مرحبا | Hello | Greeting |
| 2 | مع السلامة | Goodbye | Greeting |
| 3 | شكرا | Thank you | Greeting |
| 4 | من فضلك | Please | Greeting |
| 5 | نعم | Yes | Response |
| 6 | لا | No | Response |
| 7 | مساعدة | Help | Action |
| 8 | ماء | Water | Noun |
| 9 | أكل | Eat | Action |
| 10 | عائلة | Family | Noun |
| 11 | صديق | Friend | Noun |
| 12 | أنا | I/Me | Pronoun |
| 13 | أنت | You | Pronoun |
| 14 | حب | Love | Emotion |
| 15 | آسف | Sorry | Greeting |
| - | (idle) | No sign | Neutral |

### 3.3 Data Augmentation

**Frame-level (during feature extraction, `src/preprocessing.py --augment`):**
- Random crop and resize
- Color jitter (brightness, contrast, saturation)
- Random rotation (small angles, ±15 degrees)
- **No horizontal flip** (flipping left/right changes the meaning of signs)

**Train-time feature-level (per epoch in `SignLanguageDataset`, train Subset only):**
- Gaussian noise injection scaled by feature std
- Temporal frame masking (10–20% of frames zeroed)
- Temporal frame dropout (drop 2–4 frames + repeat neighbors)

These run on the cached `.npy` features each epoch, so they give the model fresh views without re-running the CNN — directly attacks overfitting on a small dataset.

**Preprocessing-level (`src/preprocessing.py --crop`):**
- MediaPipe Holistic SignerCropper restricts every frame to the signer's hands+upper body before the CNN, eliminating background-driven overfitting. See Section 2.2.

### 3.4 Data Split
- **5-fold cross-validation** for robust evaluation
- Stratified by class to maintain balanced representation in each fold

---

## 4. Model Architecture

### 4.1 CNN Feature Extractor

**ResNet18 (Baseline)**
- Pretrained on ImageNet
- Remove the final classification layer
- Output: 512-dimensional feature vector per frame
- Frozen during BiLSTM/Transformer training

**EfficientNet-B0 (Comparison)**
- Pretrained on ImageNet
- Remove the final classification layer
- Output: 1280-dimensional feature vector per frame
- Frozen during initial training

### 4.2 Temporal Models

**BiLSTM (Primary)**
```
Input: (batch_size, 30, feature_dim)
    |
LayerNorm
    |
Bidirectional LSTM (hidden_size=128, num_layers=2, dropout=0.5)
    |
Final hidden state concatenation -> 256-dim vector
    |
Dropout(0.5)
    |
Linear(256, 128) + ReLU + Dropout(0.2)
    |
Linear(128, num_classes)
    |
CrossEntropyLoss with label_smoothing=0.1 (training) / Softmax (inference)
```

**Regularization recipe (anti-overfitting):**
- AdamW optimizer with `weight_decay=1e-4` (replaces plain Adam)
- `CrossEntropyLoss(label_smoothing=0.1)` to discourage overconfident predictions
- BiLSTM dropout bumped from 0.3 → 0.5
- Early stopping with `min_delta=0.002` to ignore noisy gains
- Train-time feature-level augmentation in `SignLanguageDataset` (applied per epoch on the train Subset only): Gaussian noise scaled by feature std, temporal frame masking (10–20% of frames zeroed), temporal frame dropout (drop 2–4 frames + repeat neighbors)
- MediaPipe Holistic `SignerCropper` preprocessing crops each frame to the signer's hands+upper body before the CNN, removing background scarves/walls/lighting that the model otherwise memorizes. The same cropper runs in `src/inference.py` so train and inference preprocessing match.

**Transformer Encoder (Ablation)**
```
Input: (batch_size, 30, feature_dim)
    |
Positional Encoding
    |
nn.TransformerEncoder (num_layers=2, nhead=4, d_model=feature_dim, dropout=0.3)
    |
Global Average Pooling over sequence -> feature_dim vector
    |
Dropout(0.3)
    |
Linear(feature_dim, 128) + ReLU + Dropout(0.2)
    |
Linear(128, num_classes)
```

### 4.3 Ablation Studies
| Experiment | Variable | Options |
|-----------|----------|---------|
| Backbone comparison | CNN | ResNet18 vs EfficientNet-B0 |
| Training strategy | CNN state | Frozen vs Fine-tuned (last 2 layers) |
| Temporal model | Sequence model | BiLSTM vs Transformer Encoder |
| Augmentation impact | Augmentation | With vs Without augmentation |
| Signer cropping | Preprocessing | Full frame vs MediaPipe Holistic crop |
| Regularization recipe | Optimizer + dropout | Plain Adam (dropout 0.3) vs AdamW + label smoothing + train-time aug (dropout 0.5) |

---

## 5. Tech Stack

### 5.1 Core Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.10+ | Runtime |
| PyTorch | 2.0+ | Model training and inference |
| Torchvision | 0.15+ | Pretrained CNNs, image transforms |
| OpenCV | 4.8+ | Webcam capture, frame processing |
| NumPy | 1.24+ | Array operations |
| Pandas | 2.0+ | Data management |
| scikit-learn | 1.3+ | Metrics, cross-validation |
| matplotlib | 3.7+ | Visualization |
| seaborn | 0.12+ | Confusion matrix heatmaps |
| Pillow | 10.0+ | Arabic text rendering on video frames |
| arabic-reshaper | 3.0+ | Arabic letter joining/shaping for correct display |
| python-bidi | 0.6+ | Right-to-left text reordering for Arabic |
| mediapipe | 0.10+ | Hand + upper-body landmark detection for SignerCropper |

### 5.2 Web & Deployment
| Library | Purpose |
|---------|---------|
| Streamlit | Web interface |
| FastAPI | Inference API server |
| uvicorn | ASGI server |
| pyngrok | ngrok tunnel from Colab |
| streamlit-webrtc | Webcam streaming (if needed) |

### 5.3 Training & Monitoring
| Tool | Purpose |
|------|---------|
| TensorBoard | Training loss/accuracy curves, visualizations |
| Google Colab / Kaggle | GPU training environment |
| tqdm | Progress bars |

---

## 6. Web Application Features

### 6.1 Sign-to-Text Translator (Main Tab)
- Real-time webcam feed with sign recognition
- Current predicted sign displayed (Arabic + English)
- Running sentence accumulation showing recognized signs in sequence
- Tunable confidence threshold slider (controls when predictions are shown)
- Exponential moving average smoothing to reduce prediction flickering

### 6.2 Bidirectional Conversation (Conversation Tab)
- **Split-screen layout**:
  - **Left panel**: Webcam feed for deaf person's sign recognition
  - **Right panel**: Microphone input for hearing person's speech-to-text
- **Speech-to-text**: Browser Web Speech API integrated via custom Streamlit HTML component (`st.components.html()`)
- **Language support**: Arabic and English (user-selectable toggle)
- **Chat display**: Last 5-10 messages in a scrollable conversation thread
- **Message format**: Each message labeled with sender ("Sign:" or "Speech:") and timestamp

### 6.3 Sign Language Dictionary (Dictionary Tab)
- Reference page listing all supported signs
- Each entry includes:
  - Sign name in Arabic and English
  - Image or GIF showing how the sign is performed
  - Text description of the hand movement
- Serves as a user guide and learning tool

---

## 7. Project Structure
```
ArSL-Translator/
|-- prd.md                          # This document
|-- README.md                       # Setup instructions, usage guide
|-- requirements.txt                # Python dependencies
|-- .gitignore                      # Ignore data/, models/, __pycache__/
|
|-- data/
|   |-- raw/                        # Raw video frames by label (gitignored)
|   |   |-- hello/
|   |   |-- thank_you/
|   |   |-- idle/
|   |   ...
|   |-- features/                   # Pre-extracted CNN features (gitignored)
|   |   |-- resnet18/
|   |   |-- efficientnet/
|   |-- labels.json                 # Sign name -> class ID mapping
|
|-- src/
|   |-- __init__.py
|   |-- data_collection.py          # Webcam recording script
|   |-- preprocessing.py            # Frame extraction, augmentation, feature extraction
|   |-- dataset.py                  # PyTorch Dataset for frame sequences
|   |-- model.py                    # BiLSTM and Transformer model definitions
|   |-- train.py                    # Training loop with K-fold CV
|   |-- evaluate.py                 # Metrics, confusion matrix, ablation analysis
|   |-- inference.py                # Single-sequence prediction utility + per-frame feature extraction
|   |-- realtime.py                 # Real-time webcam prediction with Arabic text overlay
|   |-- cropping.py                 # MediaPipe Holistic SignerCropper (anti-overfitting preprocessing)
|   |-- utils.py                    # Shared helpers
|
|-- notebooks/
|   |-- 01_data_exploration.ipynb   # Dataset statistics and visualization
|   |-- 02_training.ipynb           # Training (Colab-compatible)
|   |-- 03_evaluation.ipynb         # Evaluation and ablation results
|
|-- app/
|   |-- streamlit_app.py            # Main Streamlit application
|   |-- api_server.py               # FastAPI inference server (runs on Colab)
|   |-- components/
|   |   |-- speech_to_text.html     # Custom HTML/JS for Web Speech API
|   |-- assets/
|       |-- sign_dictionary/        # Images/GIFs for the dictionary tab
|
|-- models/                         # Saved checkpoints (gitignored)
|   |-- best_model.pth
|   |-- training_config.json
|
|-- results/
|   |-- confusion_matrix.png
|   |-- training_curves.png
|   |-- ablation_results.json
|   |-- metrics.json
|
|-- tests/
|   |-- test_preprocessing.py
|   |-- test_model.py
|   |-- test_inference.py
```

---

## 8. Development Timeline (3 Weeks)

### Week 1: Data Collection & Baseline
| Day | Task |
|-----|------|
| 1 | Set up project structure, install dependencies, configure .gitignore |
| 2 | Build `data_collection.py` — webcam recording script with countdown, label prompts, frame saving |
| 3-4 | Record dataset: 10-15 signs + idle, 50-80 samples each. Vary backgrounds between sessions |
| 5 | Build `preprocessing.py` — frame loading, augmentation pipeline, CNN feature extraction (frozen ResNet18) |
| 6 | Build `dataset.py` and `model.py` — PyTorch Dataset, BiLSTM architecture |
| 7 | Train baseline BiLSTM on ResNet18 features. Verify pipeline works end-to-end. Target: any accuracy above random |

**Week 1 Deliverable**: Working data pipeline + baseline model with initial accuracy numbers

### Week 2: Model Training & Ablation Studies
| Day | Task |
|-----|------|
| 8 | Implement 5-fold cross-validation in `train.py`. Run full BiLSTM + ResNet18 experiment |
| 9 | Extract EfficientNet-B0 features. Run BiLSTM + EfficientNet-B0 experiment |
| 10 | Implement Transformer encoder in `model.py`. Run Transformer + ResNet18 experiment |
| 11 | Run ablation: with vs without augmentation. Run fine-tuned CNN experiment (if time) |
| 12 | Build `evaluate.py` — confusion matrix, per-class metrics, ablation comparison tables |
| 13 | Complete `notebooks/02_training.ipynb` and `notebooks/03_evaluation.ipynb` |
| 14 | Select best model configuration. Save final model checkpoint |

**Week 2 Deliverable**: Trained model achieving 70%+ accuracy, complete ablation study results

### Week 3: Web App & Deliverables
| Day | Task |
|-----|------|
| 15 | Build `api_server.py` — FastAPI with model loading, inference endpoint, ngrok setup |
| 16 | Build `streamlit_app.py` — webcam feed, prediction display, confidence slider, sentence accumulation |
| 17 | Build conversation tab — split screen, speech-to-text HTML component, chat thread |
| 18 | Build sign dictionary tab — display all signs with images and descriptions |
| 19 | Integration testing, bug fixes, performance tuning (EMA smoothing, latency) |
| 20 | Write README, generate final results, capture demo screenshots/recordings |
| 21 | Prepare capstone report and presentation slides |

**Week 3 Deliverable**: Complete web application, capstone report, presentation slides

---

## 9. Evaluation Plan

### 9.1 Classification Metrics
- **Accuracy**: Overall correct predictions / total predictions
- **Precision**: Per-class and macro-averaged
- **Recall**: Per-class and macro-averaged
- **F1-Score**: Per-class and macro-averaged
- **Confusion Matrix**: Heatmap showing prediction patterns and common confusions

### 9.2 Ablation Studies
| # | Experiment | Comparison |
|---|-----------|------------|
| 1 | CNN backbone | ResNet18 vs EfficientNet-B0 |
| 2 | Training strategy | Frozen CNN vs Fine-tuned (last 2 layers) |
| 3 | Temporal model | BiLSTM vs Transformer Encoder |
| 4 | Augmentation | With augmentation vs Without augmentation |

Each experiment reports: accuracy, F1-score, training time, and inference latency.

### 9.3 Real-time Performance
- **Inference latency**: Milliseconds per prediction (30-frame sequence)
- **End-to-end FPS**: Frames per second in the Streamlit demo
- **Target**: Usable real-time experience (predictions within 500ms)

### 9.4 Evaluation Protocol
- 5-fold stratified cross-validation across all experiments
- Report mean and standard deviation of all metrics across folds
- Final model evaluated on a held-out portion not used in any fold

---

## 10. Risks and Mitigations

### 10.1 Dataset Quality (Small, Single-Signer)
**Risk**: 50-80 samples per sign from a single signer may cause overfitting to one person's signing style, hand shape, and appearance.

**Mitigations**:
- Frame-level data augmentation (crop, jitter, rotation) during feature extraction
- Per-epoch train-time feature augmentation (Gaussian noise, temporal masking, frame dropout) to give the model fresh views every epoch without re-running the CNN
- AdamW + label smoothing + dropout 0.5 + early-stopping `min_delta` regularization recipe
- MediaPipe Holistic `SignerCropper` removes background entirely so the CNN cannot memorize the recording room/clothing
- Varied backgrounds and lighting across recording sessions
- 5-fold cross-validation for robust performance estimation
- If accuracy is too low, prioritize collecting more samples for the worst-performing signs

### 10.2 Real-Time Inference Speed on CPU
**Risk**: Running CNN + temporal model locally on CPU may be too slow for a real-time demo.

**Mitigations**:
- Primary strategy: offload inference to Colab GPU via FastAPI + ngrok tunnel
- Frozen CNN features can be pre-computed — only the lightweight BiLSTM runs per prediction
- If Colab is unreliable during demo, have a local fallback with pre-extracted features
- Exponential moving average smoothing masks minor latency issues

### 10.3 Three-Week Time Pressure
**Risk**: The 3-week timeline is tight for data collection + model training + web app + report.

**Mitigations**:
- **Week 1 priority**: Get data collected and baseline working. Everything else depends on this
- **Stretch goals**: Transformer encoder and CNN fine-tuning are ablation experiments, not blockers. If time is short, report only BiLSTM + frozen ResNet18 results
- **Streamlit**: Chosen specifically for rapid prototyping over more complex frontend frameworks
- **Pre-extract features**: Saves hours of training time by avoiding CNN forward passes during every epoch

### 10.4 Web Speech API Browser Compatibility
**Risk**: The Browser Web Speech API has inconsistent support across browsers and may not work well for Arabic.

**Mitigations**:
- Recommend Chrome (best Web Speech API support)
- Test Arabic speech recognition early in Week 3
- Fallback: if Arabic recognition is poor, support English-only speech input and note the limitation

### 10.5 ngrok Tunnel Reliability
**Risk**: ngrok free tier has session limits and the URL changes every restart.

**Mitigations**:
- Document the ngrok setup clearly so it can be restarted quickly before a demo
- Have a local CPU inference fallback ready
- Consider upgrading to ngrok paid tier ($8/month) for a stable URL during the demo period

---

## 11. Success Criteria

| Criteria | Target |
|----------|--------|
| Number of recognized signs | 10-15 + idle |
| Classification accuracy | 70%+ (5-fold CV mean) |
| Ablation studies completed | At least 3 of 4 |
| Real-time demo | Working end-to-end with webcam |
| Conversation feature | Bidirectional sign ↔ speech communication |
| Sign dictionary | Complete reference for all supported signs |
| Inference latency | Under 500ms per prediction |
| Deliverables | Code repo, report, presentation slides |
