
import cv2
import mediapipe as mp
import csv
import random
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# CONFIGURATION
# ==========================================

LETTERS = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

SPLITS = ["train", "test"]

SAMPLES_PER_LETTER = 100

CONFIDENCE = 0.1

random.seed(42)

# ==========================================
# CLAHE PREPROCESSING
# ==========================================

def apply_clahe(image):

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(l_channel)

    merged = cv2.merge([
        enhanced,
        a_channel,
        b_channel
    ])

    return cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2BGR
    )


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE
)

# ==========================================
# EXPERIMENT FUNCTION
# ==========================================

all_results = []

def process_dataset(landmarker, split, method):

    print("\n====================================")
    print(f"SPLIT: {split.upper()} | METHOD: {method}")
    print("====================================")

    for letter in LETTERS:

        folder = DATASET_DIR / split / letter

        image_paths = list(folder.glob("*"))

        random.shuffle(image_paths)

        image_paths = image_paths[:SAMPLES_PER_LETTER]

        detected = 0
        failed = 0

        for image_path in image_paths:

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            if method == "CLAHE":
                image = apply_clahe(image)

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect(mp_image)

            if result.hand_landmarks:
                status = "DETECTED"
                detected += 1
            else:
                status = "NOT DETECTED"
                failed += 1

        total = detected + failed

        rate = (
            detected / total * 100
            if total else 0
        )

        all_results.append([
            split,
            method,
            letter,
            total,
            detected,
            failed,
            round(rate, 2)
        ])

        print(
            f"{letter}: {detected}/{total} "
            f"({rate:.2f}%)"
        )


# ==========================================
# RUN EXPERIMENT
# ==========================================

print("\n====================================")
print("ALL LETTERS PREPROCESSING EXPERIMENT")
print("====================================")

print(f"Letters: {len(LETTERS)}")
print(f"Samples per letter: {SAMPLES_PER_LETTER}")
print(f"Confidence: {CONFIDENCE}")

with HandLandmarker.create_from_options(options) as landmarker:

    for split in SPLITS:

        for method in ["Original", "CLAHE"]:

            process_dataset(
                landmarker,
                split,
                method
            )


# ==========================================
# SAVE DETAILED RESULTS
# ==========================================

report_path = (
    PROCESSED_DIR /
    "all_letters_preprocessing_results.csv"
)

with open(report_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Dataset",
        "Method",
        "Letter",
        "Total Images",
        "Detected",
        "Failed",
        "Detection Rate"
    ])

    writer.writerows(all_results)


# ==========================================
# FINAL COMPARISON
# ==========================================

print("\n====================================")
print("FINAL PREPROCESSING COMPARISON")
print("====================================")

for split in SPLITS:

    print(f"\n{split.upper()} DATASET")

    for method in ["Original", "CLAHE"]:

        rows = [
            row for row in all_results
            if row[0] == split and row[1] == method
        ]

        total_images = sum(row[3] for row in rows)
        total_detected = sum(row[4] for row in rows)

        rate = (
            total_detected / total_images * 100
            if total_images else 0
        )

        print(
            f"{method}: "
            f"{total_detected}/{total_images} "
            f"({rate:.2f}%)"
        )

print("\n====================================")
print("EXPERIMENT COMPLETED!")
print("====================================")

print(f"\nReport saved at:\n{report_path}")
