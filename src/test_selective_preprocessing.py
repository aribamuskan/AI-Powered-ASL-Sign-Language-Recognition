
import os
import cv2
import csv
import json
import random
import numpy as np
import mediapipe as mp

from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "test"
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "selective_preprocessing_results.csv"
OUTPUT_JSON = OUTPUT_DIR / "selective_preprocessing_report.json"

LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "I", "K", "L", "M", "N", "O", "P", "Q",
    "R", "S", "T", "U", "V", "W", "X", "Y"
]

SAMPLES_PER_LETTER = 200
DETECTION_CONFIDENCE = 0.1
RANDOM_SEED = 42

# ==========================================
# MEDIAPIPE TASKS SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=DETECTION_CONFIDENCE,
    min_hand_presence_confidence=DETECTION_CONFIDENCE
)

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def apply_clahe(image):
    """
    Apply CLAHE to the LAB color space.
    """

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )


# ==========================================
# HAND DETECTION
# ==========================================

def detect_hand(landmarker, image):

    height, width = image.shape[:2]

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    return len(result.hand_landmarks) > 0


# ==========================================
# SELECT FIXED IMAGE SAMPLES
# ==========================================

def select_images():

    random.seed(RANDOM_SEED)

    selected_images = {}

    print("\nSelecting fixed image samples...\n")

    for letter in LETTERS:

        class_folder = DATASET_PATH / letter

        if not class_folder.exists():
            print(f"WARNING: Folder missing: {letter}")
            continue

        image_paths = [
            path for path in class_folder.iterdir()
            if path.suffix.lower() in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]
        ]

        image_paths.sort()

        random.shuffle(image_paths)

        selected = image_paths[:SAMPLES_PER_LETTER]

        selected_images[letter] = selected

        print(
            f"{letter}: {len(selected)} images selected"
        )

    return selected_images


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def run_experiment():

    selected_images = select_images()

    results = []

    summary = defaultdict(
        lambda: {
            "original_detected": 0,
            "original_failed": 0,
            "clahe_detected": 0,
            "clahe_failed": 0,
            "total": 0
        }
    )

    total_original = 0
    total_clahe = 0
    total_images = 0

    print("\nStarting preprocessing experiment...\n")

    with HandLandmarker.create_from_options(options) as landmarker:

        for letter, image_paths in selected_images.items():

            print(f"\nProcessing Letter: {letter}")

            for index, image_path in enumerate(image_paths, start=1):

                image = cv2.imread(str(image_path))

                if image is None:
                    print(f"Could not read: {image_path}")
                    continue

                # Keep original image dimensions consistent
                height, width = image.shape[:2]

                scale = 512 / max(height, width)

                if scale < 1:
                    new_width = int(width * scale)
                    new_height = int(height * scale)

                    image = cv2.resize(
                        image,
                        (new_width, new_height),
                        interpolation=cv2.INTER_AREA
                    )

                # Same source image for both methods
                clahe_image = apply_clahe(image)

                # Original detection
                original_detected = detect_hand(
                    landmarker,
                    image
                )

                # CLAHE detection
                clahe_detected = detect_hand(
                    landmarker,
                    clahe_image
                )

                # Update statistics
                stats = summary[letter]

                stats["total"] += 1

                if original_detected:
                    stats["original_detected"] += 1
                    total_original += 1
                else:
                    stats["original_failed"] += 1

                if clahe_detected:
                    stats["clahe_detected"] += 1
                    total_clahe += 1
                else:
                    stats["clahe_failed"] += 1

                total_images += 1

                results.append({
                    "letter": letter,
                    "image": image_path.name,
                    "original_detected": original_detected,
                    "clahe_detected": clahe_detected
                })

                if index % 25 == 0:
                    print(
                        f"  Processed {index}/{len(image_paths)}"
                    )

            print(f"Completed Letter: {letter}")

    # ======================================
    # SAVE CSV RESULTS
    # ======================================

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "letter",
                "image",
                "original_detected",
                "clahe_detected"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # ======================================
    # GENERATE SUMMARY
    # ======================================

    report = {
        "experiment": "Paired Original vs CLAHE",
        "confidence_threshold": DETECTION_CONFIDENCE,
        "samples_per_letter": SAMPLES_PER_LETTER,
        "random_seed": RANDOM_SEED,
        "total_images": total_images,
        "original": {
            "detected": total_original,
            "failed": total_images - total_original,
            "detection_rate": round(
                total_original / total_images * 100, 2
            ) if total_images else 0
        },
        "clahe": {
            "detected": total_clahe,
            "failed": total_images - total_clahe,
            "detection_rate": round(
                total_clahe / total_images * 100, 2
            ) if total_images else 0
        },
        "per_letter": {}
    }

    print("\n\n========== FINAL RESULTS ==========")

    print(
        f"\nTotal Images: {total_images}"
    )

    print(
        f"Original Detection: {total_original}/{total_images}"
    )

    print(
        f"CLAHE Detection: {total_clahe}/{total_images}"
    )

    if total_images:

        original_rate = total_original / total_images * 100
        clahe_rate = total_clahe / total_images * 100

        print(
            f"\nOriginal Detection Rate: {original_rate:.2f}%"
        )

        print(
            f"CLAHE Detection Rate: {clahe_rate:.2f}%"
        )

        print(
            f"Difference: {clahe_rate - original_rate:+.2f}%"
        )

    print("\n========== PER LETTER RESULTS ==========")

    for letter, stats in summary.items():

        total = stats["total"]

        if total == 0:
            continue

        original_rate = (
            stats["original_detected"] / total
        ) * 100

        clahe_rate = (
            stats["clahe_detected"] / total
        ) * 100

        difference = clahe_rate - original_rate

        report["per_letter"][letter] = {
            **stats,
            "original_rate": round(original_rate, 2),
            "clahe_rate": round(clahe_rate, 2),
            "difference": round(difference, 2)
        }

        print(
            f"{letter}: "
            f"Original={original_rate:.2f}% | "
            f"CLAHE={clahe_rate:.2f}% | "
            f"Difference={difference:+.2f}%"
        )

    # ======================================
    # SAVE JSON REPORT
    # ======================================

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n====================================")
    print("Experiment completed successfully!")
    print(f"CSV saved: {OUTPUT_CSV}")
    print(f"Report saved: {OUTPUT_JSON}")
    print("====================================")


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    run_experiment()
