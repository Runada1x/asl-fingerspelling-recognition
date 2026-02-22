# Real-Time Sign Language Recognition System

## CE301 Capstone Project 2024-25

A computer vision system for recognizing American Sign Language (ASL) fingerspelling in real-time using webcam input.

**📑 Project Management:** [View Backlog & Roadmap](docs/BACKLOG.md)

---

## Project Overview

This project develops an accessible communication tool that translates ASL fingerspelling gestures into text. The system uses MediaPipe for hand landmark detection combined with a custom-trained machine learning classifier to recognize the 26 letters of the ASL alphabet.

### Key Features
- Real-time hand tracking and landmark detection
- ASL alphabet (A-Z) recognition
- Live webcam input processing
- Visual feedback with recognized letters
- Word formation from sequential letter recognition

---

## Technical Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌────────────┐
│   Webcam    │ ──▶ │  MediaPipe   │ ──▶ │  Classifier │ ──▶ │   Output   │
│   Input     │     │  Hand Track  │     │  (Custom)   │     │   Display  │
└─────────────┘     └──────────────┘     └─────────────┘     └────────────┘
                           │
                           ▼
                    21 Hand Landmarks
                    (x, y, z coordinates)
```

### Components
1. **Hand Detection**: MediaPipe Hands for detecting and tracking hand landmarks
2. **Feature Extraction**: Extract 21 3D landmarks (63 features) from detected hands
3. **Classification**: Custom-trained Random Forest classifier for letter recognition
4. **Interface**: OpenCV-based real-time display with visual feedback

---

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam

### Setup

1. Clone the repository:
```bash
git clone <your-gitlab-repo-url>
cd sign-language-recognition
```

2. Create virtual environment (recommended):
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Collect Training Data
```bash
python src/data_collection.py
```
Follow on-screen prompts to record hand gestures for each letter.

### 2. Train the Classifier
```bash
python src/train_model.py
```

### 3. Run Real-Time Recognition
```bash
python src/main.py
```

### Controls
- Press `q` to quit
- Press `c` to clear the current word
- Press `space` to add a space (new word)

---

## Project Structure

```
sign-language-recognition/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── src/
│   ├── main.py              # Main application entry point
│   ├── hand_detector.py     # MediaPipe hand detection wrapper
│   ├── classifier.py        # ML classifier for letter recognition
│   ├── data_collection.py   # Tool for collecting training data
│   └── train_model.py       # Model training script
├── data/
│   └── landmarks/           # Collected landmark data (generated)
├── models/
│   └── asl_classifier.pkl   # Trained model (generated)
└── docs/
    └── architecture.md      # Detailed technical documentation
```

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| opencv-python | 4.8+ | Video capture and display |
| mediapipe | 0.10+ | Hand landmark detection |
| scikit-learn | 1.3+ | Machine learning classifier |
| numpy | 1.24+ | Numerical operations |

---

## Evaluation

### Accuracy Metrics
- Per-letter recognition accuracy
- Confusion matrix analysis
- Real-time performance (FPS)

### Testing Methodology
- Cross-validation on training data
- Real-world testing with multiple users
- Varied lighting and background conditions

---

## References

1. MediaPipe Hands: https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
2. ASL Alphabet Reference: [Citation needed]
3. [Additional literature review references]

---

## Author

CE301 Capstone Project - University of Essex, 2024-25

---

## License

This project is for educational purposes as part of CE301 coursework.
