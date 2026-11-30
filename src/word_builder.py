
import cv2
import json
import time
import queue
import threading
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pyttsx3

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "asl_classifier.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.npz"
LABEL_PATH = PROJECT_ROOT / "models" / "label_encoder.json"

HISTORY_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "word_history.json"
)

DETECTION_CONFIDENCE = 0.1
CONFIDENCE_THRESHOLD = 0.60
MAX_IMAGE_DIMENSION = 512

CAMERA_INDEX = 0

# Prevent repeated accidental letter additions
STABLE_FRAMES_REQUIRED = 12


# ==========================================
# 2. TEXT TO SPEECH WORKER
# ==========================================

speech_queue = queue.Queue()


def speech_worker():

    engine = pyttsx3.init()

    engine.setProperty("rate", 150)
    engine.setProperty("volume", 1.0)

    while True:

        word = speech_queue.get()

        if word is None:
            break

        try:
            engine.say(word)
            engine.runAndWait()

        except Exception as error:
            print("Speech error:", error)

        speech_queue.task_done()

    engine.stop()


# ==========================================
# 3. LOAD MODEL AND SCALER
# ==========================================

def load_classifier():

    print("\nLoading trained ASL model...")

    model = tf.keras.models.load_model(
        CLASSIFIER_PATH
    )

    scaler_data = np.load(SCALER_PATH)

    scaler_mean = scaler_data["mean"]
    scaler_scale = scaler_data["scale"]

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    print("Model loaded successfully!")

    return model, scaler_mean, scaler_scale, labels


# ==========================================
# 4. MEDIAPIPE HAND DETECTOR
# ==========================================

def create_detector():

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

    return vision.HandLandmarker.create_from_options(
        options
    )


# ==========================================
# 5. PREPROCESSING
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
# 6. EXTRACT 63 LANDMARK FEATURES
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

    coordinates = coordinates - coordinates[0]

    scale = np.max(np.abs(coordinates))

    if scale > 1e-8:
        coordinates = coordinates / scale

    return coordinates.flatten()


# ==========================================
# 7. PREDICT SIGN
# ==========================================

def predict_letter(
    features,
    model,
    scaler_mean,
    scaler_scale,
    labels
):

    features = features.reshape(1, -1)

    scaled_features = (
        features - scaler_mean
    ) / scaler_scale

    predictions = model.predict(
        scaled_features,
        verbose=0
    )[0]

    index = int(np.argmax(predictions))

    letter = labels[index]

    confidence = float(predictions[index])

    return letter, confidence


# ==========================================
# 8. DRAW HAND LANDMARKS
# ==========================================

def draw_landmarks(frame, hand_landmarks):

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
# 9. SAVE WORD HISTORY
# ==========================================

def save_history(word):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    history = []

    if HISTORY_PATH.exists():

        try:

            with open(
                HISTORY_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                history = json.load(file)

        except (json.JSONDecodeError, OSError):
            history = []

    history.append({
        "word": word,
        "timestamp": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    })

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )


# ==========================================
# 10. WORD BUILDER APPLICATION
# ==========================================

def main():

    print("\n====================================")
    print(" ASL WORD BUILDER")
    print("====================================")

    model, scaler_mean, scaler_scale, labels = (
        load_classifier()
    )

    detector = create_detector()

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        print("ERROR: Webcam unavailable.")

        detector.close()
        return

    # Start speech thread
    speech_thread = threading.Thread(
        target=speech_worker,
        daemon=True
    )

    speech_thread.start()

    current_word = ""
    last_letter = None
    stable_count = 0
    candidate_letter = None
    previous_timestamp = 0

    spoken_words = []

    print("\nControls:")
    print("SPACE     - Add predicted letter")
    print("BACKSPACE - Delete last letter")
    print("ENTER     - Speak complete word")
    print("C         - Clear word")
    print("Q         - Exit")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            processed_frame = preprocess_frame(frame)

            rgb_frame = cv2.cvtColor(
                processed_frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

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

                features = extract_features(
                    hand_landmarks
                )

                draw_landmarks(
                    frame,
                    hand_landmarks
                )

                predicted_letter, confidence = predict_letter(
                    features,
                    model,
                    scaler_mean,
                    scaler_scale,
                    labels
                )

                if confidence >= CONFIDENCE_THRESHOLD:

                    if predicted_letter == candidate_letter:

                        stable_count += 1

                    else:

                        candidate_letter = predicted_letter
                        stable_count = 1

                    last_letter = predicted_letter

                else:

                    candidate_letter = None
                    stable_count = 0

            else:

                candidate_letter = None
                stable_count = 0

            # ==================================
            # DISPLAY PREDICTION
            # ==================================

            cv2.putText(
                frame,
                f"Prediction: {predicted_letter}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Stable Frames: {stable_count}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # ==================================
            # DISPLAY CURRENT WORD
            # ==================================

            cv2.rectangle(
                frame,
                (10, 150),
                (frame.shape[1] - 10, 220),
                (40, 40, 40),
                -1
            )

            cv2.putText(
                frame,
                f"WORD: {current_word}",
                (25, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 255),
                2
            )

            # ==================================
            # DISPLAY LAST SPOKEN WORD
            # ==================================

            last_spoken = (
                spoken_words[-1]
                if spoken_words else "None"
            )

            cv2.putText(
                frame,
                f"Last Spoken: {last_spoken}",
                (20, 255),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "SPACE:Add | ENTER:Speak | BACKSPACE:Delete | C:Clear | Q:Exit",
                (15, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "ASL Word Builder",
                frame
            )

            # ==================================
            # KEYBOARD CONTROLS
            # ==================================

            key = cv2.waitKey(1) & 0xFF

            # Add letter
            if key == 32:

                if (
                    last_letter is not None
                    and stable_count >= STABLE_FRAMES_REQUIRED
                    and len(current_word) < 30
                ):

                    current_word += last_letter

                    print(
                        "Letter added:",
                        last_letter
                    )

                    candidate_letter = None
                    stable_count = 0
                    last_letter = None

            # Backspace
            elif key == 8:

                current_word = current_word[:-1]

                print(
                    "Current word:",
                    current_word
                )

            # Speak word
            elif key == 13:

                if current_word.strip():

                    word = current_word.strip()

                    speech_queue.put(word)

                    spoken_words.append(word)

                    save_history(word)

                    print(
                        "Speaking:",
                        word
                    )

                    current_word = ""

            # Clear word
            elif key == ord("c"):

                current_word = ""

                candidate_letter = None
                stable_count = 0
                last_letter = None

                print("Word cleared.")

            # Exit
            elif key == ord("q"):

                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        detector.close()

        speech_queue.join()

        speech_queue.put(None)

        speech_thread.join(timeout=5)

        print("\nASL Word Builder stopped.")

        print("Spoken words:", spoken_words)


# ==========================================
# 11. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
