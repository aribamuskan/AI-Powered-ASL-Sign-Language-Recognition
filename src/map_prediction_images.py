
import sys
import csv
import json
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = PROJECT_ROOT / "dataset" / "raw" / "test"

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

PREDICTIONS_PATH = (
    PROJECT_ROOT / "dataset" / "processed" /
    "final_evaluation" / "test_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "processed" /
    "final_evaluation"
)

OUTPUT_CSV = OUTPUT_DIR / "prediction_image_mapping.csv"

OUTPUT_REPORT = OUTPUT_DIR / "mapping_report.json"


# ==========================================
# SETTINGS
# ==========================================

SELECTED_LABELS = [
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y"
]

MIN_CONFIDENCE = 0.1
MAX_IMAGE_SIZE = 512


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    height, width = image.shape[:2]

    scale = min(
        MAX_IMAGE_SIZE / max(height, width),
        1.0
    )

    if scale < 1.0:

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return rgb_image


# ==========================================
# EXTRACT IMAGE PATHS
# ==========================================

def main():

    print("\n========== IMAGE MAPPING ==========")

    if not TEST_DIR.exists():
        raise FileNotFoundError(TEST_DIR)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    print(
        "Prediction rows:",
        len(predictions)
    )

    # ======================================
    # INITIALIZE MEDIAPIPE
    # ======================================

    options = vision.HandLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.IMAGE,

        num_hands=1,

        min_hand_detection_confidence=MIN_CONFIDENCE,

        min_hand_presence_confidence=MIN_CONFIDENCE,

        min_tracking_confidence=MIN_CONFIDENCE

    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    successful_images = []
    failed_images = []

    # ======================================
    # COLLECT IMAGES
    # ======================================

    image_paths = []

    for label in SELECTED_LABELS:

        class_dir = TEST_DIR / label

        if not class_dir.exists():
            continue

        for image_path in class_dir.glob("*.jpg"):

            image_paths.append(
                (image_path, label)
            )

    print(
        "Total original images:",
        len(image_paths)
    )

    # ======================================
    # PROCESS IMAGES
    # ======================================

    try:

        for image_path, label in tqdm(
            image_paths,
            desc="Mapping images"
        ):

            try:

                rgb_image = preprocess_image(
                    image_path
                )

                if rgb_image is None:

                    failed_images.append(
                        str(image_path.relative_to(PROJECT_ROOT))
                    )

                mp_image = mp.Image(

    image_format=mp.ImageFormat.SRGB,

    data=rgb_image

)

                result = detector.detect(mp_image)

                if not result.hand_landmarks:

                    failed_images.append(
                        str(image_path.relative_to(PROJECT_ROOT))
                    )

                    continue

                successful_images.append({

                    "image_path": str(
                        image_path.relative_to(PROJECT_ROOT)
                    ),

                    "actual_label": label

                })

            except Exception as error:

                print(
                    f"\nError: {image_path.name}: {error}"
                )

                failed_images.append(
                    str(image_path.relative_to(PROJECT_ROOT))
                )

    finally:

        detector.close()

    # ======================================
    # VALIDATE MAPPING
    # ======================================

    print("\n========== VALIDATION ==========")

    print(
        "Successful detections:",
        len(successful_images)
    )

    print(
        "Failed detections:",
        len(failed_images)
    )

    if len(successful_images) != len(predictions):

        print("\nERROR: Row counts do not match!")

        print(
            "Mapped images:",
            len(successful_images)
        )

        print(
            "Predictions:",
            len(predictions)
        )

        print(
            "Do not use this mapping for image inspection."
        )

        print(
            "Check extraction order and preprocessing."
        )

        return

    # ======================================
    # COMBINE PREDICTIONS
    # ======================================

    mapping = pd.DataFrame(successful_images)

    # Validate actual labels before combining
    actual_labels_match = (
        mapping["actual_label"].reset_index(drop=True)
        == predictions["actual_label"].reset_index(drop=True)
    )

    if not actual_labels_match.all():

        print("\nERROR: Actual labels do not match row-by-row!")

        print(
            "Mismatched rows:",
            int((~actual_labels_match).sum())
        )

        print(
            "\nDo not use this mapping."
        )

        return

    # Create combined dataframe without duplicate columns
    combined = pd.DataFrame({

        "image_path": mapping["image_path"],

        "actual_label": mapping["actual_label"],

        "predicted_label": predictions["predicted_label"],

        "confidence": predictions["confidence"],

        "correct": predictions["correct"]

    })

    # ======================================
    # SAVE MAPPING
    # ======================================

    combined.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\nActual labels matched successfully!")

    print(
        "Total mapped predictions:",
        len(combined)
    )

    # ======================================
    # TOP CONFUSION PAIRS
    # ======================================

    wrong = combined[
        combined["actual_label"]
        != combined["predicted_label"]
    ]

    print("\n========== TOP CONFUSION PAIRS ==========")

    print(

        wrong.groupby(
            ["actual_label", "predicted_label"]
        )
        .size()
        .sort_values(ascending=False)
        .head(15)
        .to_string()

    )


    # ======================================
    # SAVE REPORT
    # ======================================

    report = {

        "total_original_images": len(image_paths),

        "successful_detections": len(successful_images),

        "failed_detections": len(failed_images),

        "prediction_rows": len(predictions),

        "mapping_rows": len(combined),

        "mapping_validated": True,

        "failed_image_paths": failed_images

    }

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n========== SUCCESS ==========")

    print(
        "Mapping saved:",
        OUTPUT_CSV
    )

    print(
        "Report saved:",
        OUTPUT_REPORT
    )

    print("\nTop confusion pairs:")

    wrong = combined[
        combined["actual_label"]
        != combined["predicted_label"]
    ]

    print(

        wrong.groupby(
            ["actual_label", "predicted_label"]
        )
        .size()
        .sort_values(ascending=False)
        .head(15)
        .to_string()

    )


if __name__ == "__main__":
    main()
