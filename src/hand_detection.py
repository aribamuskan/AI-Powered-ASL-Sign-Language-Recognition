import csv
import json
import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# Static ASL letters
SELECTED_LABELS = [
    chr(letter)
    for letter in range(ord("A"), ord("Z") + 1)
    if chr(letter) not in ["J", "Z"]
]

IMAGE_SIZE = (224, 224)


# ==========================================
# MEDIAPIPE HAND DETECTOR
# ==========================================

def create_hand_detector():

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )

    return vision.HandLandmarker.create_from_options(options)


# ==========================================
# LANDMARK NORMALIZATION
# ==========================================

def normalize_landmarks(hand_landmarks):

    coordinates = np.array(
        [
            [landmark.x, landmark.y, landmark.z]
            for landmark in hand_landmarks
        ],
        dtype=np.float32
    )

    # Make wrist the reference point
    coordinates = coordinates - coordinates[0]

    # Scale coordinates using maximum absolute value
    scale = np.max(np.abs(coordinates))

    if scale > 0:
        coordinates = coordinates / scale

    return coordinates.flatten()


# ==========================================
# PROCESS SINGLE IMAGE
# ==========================================

def extract_features(image_path, detector):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    results = detector.detect(mp_image)

    if not results.hand_landmarks:
        return None

    landmarks = results.hand_landmarks[0]

    return normalize_landmarks(landmarks)


# ==========================================
# PROCESS DATASET SPLIT
# ==========================================

def process_dataset_split(split_name, detector):

    split_dir = DATASET_DIR / split_name

    output_path = OUTPUT_DIR / f"{split_name}_features.csv"

    features_list = []
    labels_list = []

    failed_images = 0
    processed_images = 0

    image_paths = []

    for label in SELECTED_LABELS:

        class_dir = split_dir / label

        if not class_dir.exists():
            print(f"Warning: Class folder missing: {label}")
            continue

        image_paths.extend(
            [(path, label) for path in class_dir.glob("*.jpg")]
        )

    print(f"\nProcessing {split_name} dataset...")
    print(f"Total selected images: {len(image_paths)}")

    for image_path, label in tqdm(
        image_paths,
        desc=f"Extracting {split_name}"
    ):

        features = extract_features(
            image_path,
            detector
        )

        if features is None:
            failed_images += 1
            continue

        features_list.append(features)
        labels_list.append(label)

        processed_images += 1

    # Save extracted features
    if features_list:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        feature_array = np.array(
            features_list,
            dtype=np.float32
        )

        label_array = np.array(labels_list)

        csv_data = np.column_stack(
            (label_array, feature_array)
        )

        headers = ["label"] + [
            f"feature_{i}"
            for i in range(63)
        ]

        with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow(headers)
            writer.writerows(csv_data)

    summary = {
        "split": split_name,
        "total_images": len(image_paths),
        "successful_images": processed_images,
        "failed_images": failed_images,
        "selected_classes": SELECTED_LABELS,
        "feature_count": 63
    }

    print(f"\n{split_name.upper()} SUMMARY")
    print("-" * 40)
    print("Total images:", len(image_paths))
    print("Successfully processed:", processed_images)
    print("Failed images:", failed_images)
    print("Features per image: 63")
    print("Saved file:", output_path)

    return summary


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 55)
    print("       ASL LANDMARK FEATURE EXTRACTION")
    print("=" * 55)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}"
        )

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    detector = create_hand_detector()

    summaries = []

    try:

        for split in ["train", "test"]:

            summary = process_dataset_split(
                split,
                detector
            )

            summaries.append(summary)

    finally:

        detector.close()

    # Save extraction report
    report_path = OUTPUT_DIR / "extraction_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summaries,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("FEATURE EXTRACTION COMPLETED!")
    print("=" * 55)

    for summary in summaries:

        print(
            f"{summary['split'].upper()}: "
            f"{summary['successful_images']} successful, "
            f"{summary['failed_images']} failed"
        )

    print("\nExtraction report:", report_path)


if __name__ == "__main__":
    main()