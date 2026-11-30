
import cv2
import mediapipe as mp
import csv
import random
import numpy as np
from pathlib import Path

# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "raw" / "test" / "O"
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

REPORT_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "O_preprocessing_results.csv"
)

# =====================================
# SELECT 20 RANDOM IMAGES
# =====================================

image_paths = list(DATASET_DIR.glob("*"))

random.seed(42)
random.shuffle(image_paths)

image_paths = image_paths[:20]

if not image_paths:
    raise FileNotFoundError("O dataset images not found!")

print("\n======================================")
print(" O LETTER PREPROCESSING EXPERIMENT")
print("======================================")

print(f"Images selected: {len(image_paths)}")

# =====================================
# PREPROCESSING FUNCTIONS
# =====================================

def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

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


def adjust_brightness(image):

    return cv2.convertScaleAbs(
        image,
        alpha=1.0,
        beta=35
    )


def resize_image(image):

    height, width = image.shape[:2]

    scale = 512 / max(height, width)

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )


# =====================================
# PREPROCESSING METHODS
# =====================================

methods = {
    "Original": lambda img: img,
    "CLAHE": apply_clahe,
    "Brightness": adjust_brightness,
    "Resize": resize_image
}

# =====================================
# MEDIAPIPE SETUP
# =====================================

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
    min_hand_detection_confidence=0.1,
    min_hand_presence_confidence=0.1
)

all_results = []

# =====================================
# RUN EXPERIMENT
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    for method_name, preprocess_function in methods.items():

        detected = 0
        failed = 0

        print(f"\nTesting method: {method_name}")

        for index, image_path in enumerate(image_paths, start=1):

            original = cv2.imread(str(image_path))

            if original is None:
                continue

            processed = preprocess_function(original.copy())

            rgb = cv2.cvtColor(
                processed,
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

            all_results.append([
                method_name,
                image_path.name,
                status
            ])

            print(
                f"{index}/20 | "
                f"{image_path.name} | {status}"
            )

        total = detected + failed

        rate = (
            detected / total * 100
            if total else 0
        )

        print("--------------------------------------")
        print(f"Method: {method_name}")
        print(f"Detected: {detected}")
        print(f"Failed: {failed}")
        print(f"Detection Rate: {rate:.2f}%")
        print("--------------------------------------")

# =====================================
# SAVE RESULTS
# =====================================

with open(REPORT_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Preprocessing Method",
        "Image Name",
        "Detection Status"
    ])

    writer.writerows(all_results)

# =====================================
# FINAL SUMMARY
# =====================================

print("\n======================================")
print(" FINAL PREPROCESSING COMPARISON")
print("======================================")

for method_name in methods:

    method_results = [
        row for row in all_results
        if row[0] == method_name
    ]

    detected = sum(
        1 for row in method_results
        if row[2] == "DETECTED"
    )

    total = len(method_results)

    rate = (
        detected / total * 100
        if total else 0
    )

    print(
        f"{method_name}: "
        f"{detected}/{total} "
        f"({rate:.2f}%)"
    )

print("\nReport saved at:")
print(REPORT_PATH)

print("\nEXPERIMENT COMPLETED!")
