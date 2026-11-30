# 🤟 AI-Powered ASL Sign Language Recognition System

### Real-Time American Sign Language Alphabet Recognition Using Deep Learning and Computer Vision

## 📌 Project Overview

The AI-Powered ASL Sign Language Recognition System is a computer vision and deep learning-based application designed to recognize American Sign Language (ASL) alphabet gestures through a webcam.

The system uses MediaPipe to detect hand landmarks and extract numerical features. These features are then passed to a trained Artificial Neural Network (ANN) model to predict the corresponding alphabet letter.

The application also provides an interactive interface where users can build words from recognized letters, listen to completed words using text-to-speech, and view their recognition history.

## 🎯 Project Objectives

- Develop a real-time hand gesture recognition system.
- Recognize static ASL alphabet gestures using deep learning.
- Extract hand landmarks using MediaPipe.
- Train an ANN classification model.
- Convert recognized gestures into alphabet letters.
- Allow users to build words using recognized letters.
- Provide text-to-speech functionality.
- Maintain a history of generated words.

## ✨ Key Features

### 1. Real-Time Hand Detection
- Webcam-based hand detection.
- MediaPipe hand landmark detection.
- Detection of 21 hand landmarks.

### 2. ASL Alphabet Recognition
- Recognizes 24 static alphabet classes.
- Uses a trained ANN classification model.
- Displays predicted letters and confidence scores.

### 3. Automatic Word Builder
- Recognizes alphabet gestures through a webcam.
- Adds stable predictions to a word.
- Supports adding and deleting letters.
- Allows users to clear completed words.

### 4. Text-to-Speech
- Converts completed words into spoken audio.
- Uses the Pyttsx3 library.

### 5. Recognition History
- Saves completed words.
- Stores date and time.
- Uses JSON for local history storage.

### 6. Interactive Dashboard
- Home dashboard.
- Live Recognition.
- Word Builder.
- Recognition History.
- About section.

## 🧠 Supported ASL Alphabet

The system currently supports 24 static alphabet classes:

A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y.

**Note:** J and Z are excluded because their ASL representations involve movement. This project focuses on static alphabet fingerspelling recognition, not complete ASL language translation.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | ANN model development |
| MediaPipe | Hand landmark detection |
| OpenCV | Image processing and webcam |
| NumPy | Numerical computations |
| Pandas | Dataset processing |
| Scikit-learn | Feature scaling and evaluation |
| Matplotlib | Data visualization |
| Streamlit | Web application interface |
| Streamlit-WebRTC | Live webcam integration |
| Pyttsx3 | Text-to-speech |
| Hugging Face Datasets | Dataset loading |

## 📂 Dataset Information

The project uses the ASL-HG dataset available on Hugging Face.

Dataset: `juanjodurillo/asl-hg`

Original dataset:
- 36 classes.
- 28,800 training images.
- 7,200 testing images.
- 800 training images per class.
- 200 testing images per class.

Selected project classes:
- 24 static alphabet letters.
- 19,200 original training images.
- 4,800 original testing images.

The dataset was organized into training and testing directories.

## ⚙️ Feature Extraction

MediaPipe Tasks API is used to detect 21 hand landmarks.

Each landmark contains three coordinates:

- X coordinate
- Y coordinate
- Z coordinate

Total extracted features:

21 landmarks × 3 coordinates = 63 features.

The extracted coordinates are normalized using wrist-relative positioning and maximum absolute value normalization.

Feature extraction results at confidence threshold 0.1:

| Dataset | Original Images | Successful Extraction | Detection Rate |
|---|---:|---:|---:|
| Training | 19,200 | 17,799 | 92.70% |
| Testing | 4,800 | 4,268 | 88.92% |

Images where hand landmarks could not be detected were excluded from classifier training and evaluation.

## 🏗️ ANN Model Architecture

The project uses an Artificial Neural Network for alphabet classification.

Model architecture:

1. Input Layer: 63 features
2. Dense Layer: 128 neurons, ReLU
3. Batch Normalization
4. Dropout: 0.3
5. Dense Layer: 64 neurons, ReLU
6. Batch Normalization
7. Dropout: 0.2
8. Dense Layer: 32 neurons, ReLU
9. Output Layer: 24 neurons, Softmax

### Training Configuration

- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Sparse Categorical Crossentropy
- Validation Split: 20%
- Early Stopping: Enabled
- Model Checkpoint: Enabled
- Learning Rate Reduction: Enabled
- Class Weighting: Enabled

Best validation accuracy achieved: **99.83%**

## 📊 Model Evaluation Results

The trained ANN model was evaluated on the extracted test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 89.20% |
| Macro Precision | 85.11% |
| Macro Recall | 85.07% |
| Macro F1-Score | 84.56% |

Evaluation dataset:
- Successfully extracted test images: 4,268
- Correct predictions: 3,807
- Incorrect predictions: 461

**Important:** The 89.20% accuracy is calculated only on images where MediaPipe successfully detected hand landmarks. It is not the end-to-end accuracy over all 4,800 original test images.

### Evaluation Visualizations

The project includes:

- Confusion Matrix
- Training Accuracy Plot
- Training Loss Plot
- Classification Report
- Top Confusion Pairs
- Gesture Comparison Images
- Landmark Feature Analysis

These results are available in:

`dataset/processed/final_evaluation/`

## 📁 Project Structure

```text
ASL-Sign-Language-Recognition/
│
├── dataset/
│   ├── raw/
│   │   ├── train/
│   │   └── test/
│   │
│   └── processed/
│       ├── training_results/
│       ├── final_evaluation/
│       ├── train_features_conf_0.1.csv
│       ├── test_features_conf_0.1.csv
│       └── word_history.json
│
├── models/
│   ├── hand_landmarker.task
│   ├── asl_classifier.keras
│   ├── scaler.npz
│   └── label_encoder.json
│
├── src/
│   ├── download_dataset.py
│   ├── verify_dataset.py
│   ├── feature_extraction.py
│   ├── hand_tracker.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── real_time_prediction.py
│   ├── live_recognition.py
│   ├── word_builder.py
│   ├── inspect_confusions.py
│   ├── visualize_confusions.py
│   └── analyze_AS_landmarks.py
│
├── notebooks/
│
├── app.py
├── app_backup.py
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd ASL-Sign-Language-Recognition
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 How to Use

1. Run the Streamlit application.
2. Open the Home dashboard.
3. Navigate to Live Recognition.
4. Allow webcam permission.
5. Show an ASL alphabet gesture.
6. View the predicted letter and confidence score.
7. Open Word Builder.
8. Show a gesture and wait until its prediction becomes stable.
9. Press Add Recognized Letter.
10. Build a word using multiple gestures.
11. Press Speak Word to hear the completed word.
12. Visit History to view saved words.

## 🔬 Experimental Analysis

Several experiments were conducted to improve hand landmark detection.

These included:

- Detection confidence threshold comparison.
- Original image preprocessing.
- CLAHE preprocessing.
- Brightness adjustment.
- Image resizing experiments.
- Failed landmark detection analysis.
- A and S gesture comparison.

The experiments showed that preprocessing methods can affect different alphabet classes differently. Original preprocessing at confidence threshold 0.1 was selected for the final feature extraction pipeline based on overall detection performance.

## ⚠️ Limitations

- The current system recognizes static alphabet gestures only.
- J and Z are not included.
- Recognition depends on successful hand detection.
- Lighting and camera positioning can affect predictions.
- Some visually similar gestures may be confused.
- The current system does not translate complete ASL sentences or dynamic signs.

## 🔮 Future Enhancements

- Dynamic ASL gesture recognition.
- Complete word and sentence recognition.
- Facial expression analysis.
- Improved recognition accuracy.
- Support for multiple sign languages.
- Mobile application integration.
- Cloud-based deployment.
- Improved user personalization.

## 👩‍💻 Project Information

**Project Name:** AI-Powered ASL Sign Language Recognition System

**Domain:** Artificial Intelligence, Deep Learning and Computer Vision

**Application Type:** Real-Time Webcam-Based Recognition System

**Development Language:** Python

**Project Type:** Final Year Project (FYP)

## 📜 License

This project is developed for academic and educational purposes.

Dataset usage is subject to the original dataset's licensing and terms.
## ?? Live Demo

Try the live application:

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-powered-asl-sign-language-recognition-dg6o2gbyfjda5va7vh8mv.streamlit.app/)

**Live Application:** https://ai-powered-asl-sign-language-recognition-dg6o2gbyfjda5va7vh8mv.streamlit.app/

