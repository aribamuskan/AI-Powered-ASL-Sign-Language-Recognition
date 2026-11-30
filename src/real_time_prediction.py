
import cv2
import json
import time
import numpy as np
import mediapipe as mp
import tensorflow as tf

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "asl_classifier.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.npz"
LABEL_PATH = PROJECT_ROOT / "models" / "label_encoder.json"

DETECTION_CONFIDENCE = 0.1
MAX_IMAGE_DIMENSION = 512
CONFIDENCE_THRESHOLD = 0.60

CAMERA_INDEX = 0


# ==========================================
# 2. LOAD TRAINED CLASSIFIER
# ==========================================

def load_classifier():

    print("\nLoading ASL classifier...")

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(CLASSIFIER_PATH)

    if not SCALER_PATH.exists():
        raise FileNotFoundError(SCALER_PATH)

    if not LABEL_PATH.exists():
        raise FileNotFoundError(LABEL_PATH)

    model = tf.keras.models.load_model(
        CLASSIFIER_PATH
    )

    scaler_data = np.load(SCALER_PATH)

    scaler_mean = scaler_data["mean"]
    scaler_scale = scaler_data["scale"]

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    print("Classifier loaded successfully!")
    print("Supported letters:", labels)

    return model, scaler_mean, scaler_scale, labels


# ==========================================
# 3. CREATE MEDIAPIPE HAND DETECTOR
# ==========================================

def create_hand_detector():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    options = vision.HandLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_hands=1,

        min_hand_detection_confidence=DETECTION_CONFIDENCE,

        min_hand_presence_confidence=DETECTION_CONFIDENCE,

        min_tracking_confidence=DETECTION_CONFIDENCE
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    return detector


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

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized


# ==========================================
# 5. LANDMARK FEATURE EXTRACTION
# ==========================================

def extract_landmark_features(hand_landmarks):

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

    # Wrist-relative normalization
    coordinates = coordinates - coordinates[0]

    # Maximum absolute normalization
    scale = np.max(np.abs(coordinates))

    if scale > 1e-8:
        coordinates = coordinates / scale

    features = coordinates.flatten()

    if len(features) != 63:
        return None

    return features


# ==========================================
# 6. MODEL PREDICTION
# ==========================================

def predict_sign(
    features,
    model,
    scaler_mean,
    scaler_scale,
    labels
):

    features = features.reshape(1, -1)

    # Apply training scaler parameters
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

    predicted_letter = labels[predicted_index]

    confidence = float(
        predictions[predicted_index]
    )

    return predicted_letter, confidence


# ==========================================
# 7. DRAW HAND LANDMARKS
# ==========================================

def draw_hand_landmarks(frame, hand_landmarks):

    height, width = frame.shape[:2]

    points = []

    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:

        start = connection.start
        end = connection.end

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 0, 0),
            2
        )

    return frame


# ==========================================
# 8. REAL-TIME WEBCAM APPLICATION
# ==========================================

def main():

    print("\n====================================")
    print(" REAL-TIME ASL RECOGNITION SYSTEM")
    print("====================================")

    model, scaler_mean, scaler_scale, labels = (
        load_classifier()
    )

    detector = create_hand_detector()

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        print("ERROR: Webcam could not be opened.")

        detector.close()
        return

    previous_timestamp = 0

    try:

        while True:

            success, frame = camera.read()

            if not success:

                print("Unable to read webcam frame.")
                break

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Resize using training preprocessing
            processed_frame = preprocess_frame(frame)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                processed_frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # VIDEO timestamp
            timestamp_ms = int(
                time.monotonic() * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            results = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            predicted_letter = "--"
            confidence = 0.0

            if results.hand_landmarks:

                hand_landmarks = results.hand_landmarks[0]

                # Extract 63 features
                features = extract_landmark_features(
                    hand_landmarks
                )

                if features is not None:

                    predicted_letter, confidence = predict_sign(
                        features,
                        model,
                        scaler_mean,
                        scaler_scale,
                        labels
                    )

                # Draw landmarks on original frame
                draw_hand_landmarks(
                    frame,
                    hand_landmarks
                )

                # Display prediction
                if confidence >= CONFIDENCE_THRESHOLD:

                    prediction_text = (
                        f"Letter: {predicted_letter}"
                    )

                    prediction_color = (0, 255, 0)

                else:

                    prediction_text = "Low Confidence"

                    prediction_color = (0, 165, 255)

                cv2.putText(
                    frame,
                    prediction_text,
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    prediction_color,
                    3
                )

                cv2.putText(
                    frame,
                    f"Confidence: {confidence * 100:.2f}%",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "No Hand Detected",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                "Press Q to Exit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "ASL Real-Time Sign Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        detector.close()

        print("\nASL Recognition System Stopped.")


# ==========================================
# 9. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
