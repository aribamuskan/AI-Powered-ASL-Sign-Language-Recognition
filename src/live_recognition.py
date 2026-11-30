
import cv2
import json
import numpy as np
import mediapipe as mp
import tensorflow as tf

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "asl_classifier.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.npz"
LABEL_PATH = PROJECT_ROOT / "models" / "label_encoder.json"

DETECTION_CONFIDENCE = 0.1
MAX_IMAGE_DIMENSION = 512
CONFIDENCE_THRESHOLD = 0.60


# ==========================================
# 2. LOAD CLASSIFIER
# ==========================================

@tf.keras.utils.register_keras_serializable()
class DummyLayer(tf.keras.layers.Layer):
    pass


def load_classifier():

    required_files = [
        CLASSIFIER_PATH,
        SCALER_PATH,
        LABEL_PATH
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file missing: {file_path}"
            )

    model = tf.keras.models.load_model(
        CLASSIFIER_PATH,
        compile=False
    )

    scaler = np.load(SCALER_PATH)

    scaler_mean = scaler["mean"]
    scaler_scale = scaler["scale"]

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        labels = json.load(file)

    if len(labels) != 24:
        raise ValueError("Expected 24 alphabet classes.")

    return model, scaler_mean, scaler_scale, labels


# ==========================================
# 3. CREATE HAND DETECTOR
# ==========================================

def create_detector():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    options = vision.HandLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.IMAGE,

        num_hands=1,

        min_hand_detection_confidence=DETECTION_CONFIDENCE,

        min_hand_presence_confidence=DETECTION_CONFIDENCE,

        min_tracking_confidence=DETECTION_CONFIDENCE
    )

    return vision.HandLandmarker.create_from_options(
        options
    )


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_frame(frame):

    height, width = frame.shape[:2]

    scale = min(
        MAX_IMAGE_DIMENSION / width,
        MAX_IMAGE_DIMENSION / height,
        1.0
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==========================================
# 5. LANDMARK FEATURE EXTRACTION
# ==========================================

def extract_features(hand_landmarks):

    coordinates = np.array(
        [
            [
                landmark.x,
                landmark.y,
                landmark.z
            ]
            for landmark in hand_landmarks
        ],
        dtype=np.float32
    )

    # Wrist-relative coordinates
    coordinates = coordinates - coordinates[0]

    # Scale normalization
    scale = np.max(np.abs(coordinates))

    if scale > 1e-8:
        coordinates = coordinates / scale

    features = coordinates.flatten()

    if len(features) != 63:
        return None

    return features


# ==========================================
# 6. PREDICT ASL LETTER
# ==========================================

def predict_letter(
    features,
    model,
    scaler_mean,
    scaler_scale,
    labels
):

    features = np.asarray(
        features,
        dtype=np.float32
    ).reshape(1, -1)

    # Apply training scaler
    scaled_features = (
        features - scaler_mean
    ) / scaler_scale

    predictions = model.predict(
        scaled_features,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(predictions)
    )

    letter = labels[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    return letter, confidence


# ==========================================
# 7. PROCESS WEBCAM FRAME
# ==========================================

def process_frame(
    frame,
    detector,
    model,
    scaler_mean,
    scaler_scale,
    labels
):

    frame = cv2.flip(frame, 1)

    processed = preprocess_frame(frame)

    rgb_frame = cv2.cvtColor(
        processed,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    results = detector.detect(mp_image)

    result = {
        "letter": None,
        "confidence": 0.0,
        "hand_detected": False,
        "landmarks": None
    }

    if not results.hand_landmarks:
        return result

    hand_landmarks = results.hand_landmarks[0]

    features = extract_features(hand_landmarks)

    if features is None:
        return result

    letter, confidence = predict_letter(
        features,
        model,
        scaler_mean,
        scaler_scale,
        labels
    )

    result.update({
        "letter": letter,
        "confidence": confidence,
        "hand_detected": True,
        "landmarks": hand_landmarks
    })

    return result


# ==========================================
# 8. DRAW PREDICTION ON FRAME
# ==========================================

def draw_prediction(frame, result):

    if not result["hand_detected"]:

        cv2.putText(
            frame,
            "No Hand Detected",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        return frame

    letter = result["letter"]
    confidence = result["confidence"]

    color = (
        (0, 255, 0)
        if confidence >= CONFIDENCE_THRESHOLD
        else (0, 165, 255)
    )

    cv2.putText(
        frame,
        f"Letter: {letter}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        color,
        3
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence * 100:.1f}%",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    return frame
