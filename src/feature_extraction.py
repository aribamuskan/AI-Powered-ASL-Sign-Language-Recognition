
import cv2
import csv
import json
import mediapipe as mp
import numpy as np

from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

# Static ASL alphabets (J and Z excluded)
SELECTED_LABELS = [
    chr(i)
    for i in range(ord("A"), ord("Z") + 1)
    if chr(i) not in ["J", "Z"]
]

# Updated detection settings
DETECTION_CONFIDENCE = 0.1
NUM_HANDS = 1

MAX_IMAGE_DIMENSION = 512
NUMBER_OF_FEATURES = 63


# ==========================================
# 2. CREATE MEDIAPIPE DETECTOR
# ==========================================

def create_detector():

    options = vision.HandLandmarkerOptions(

        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.IMAGE,

        num_hands=NUM_HANDS,

        min_hand_detection_confidence=DETECTION_CONFIDENCE,

        min_hand_presence_confidence=DETECTION_CONFIDENCE,

        min_tracking_confidence=DETECTION_CONFIDENCE
    )

    return vision.HandLandmarker.create_from_options(options)


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    if image is None:
        return None

    height, width = image.shape[:2]

    if height == 0 or width == 0:
        return None

    scale = min(
        MAX_IMAGE_DIMENSION / width,
        MAX_IMAGE_DIMENSION / height,
        1.0
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized


# ==========================================
# 4. LANDMARK NORMALIZATION
# ==========================================

def normalize_landmarks(hand_landmarks):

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

    # Wrist as reference point
    coordinates = coordinates - coordinates[0]

    # Scale normalization
    scale = np.max(np.abs(coordinates))

    if scale > 1e-8:
        coordinates = coordinates / scale

    return coordinates.flatten()


# ==========================================
# 5. EXTRACT FEATURES FROM IMAGE
# ==========================================

def extract_features(image_path, detector):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # Original preprocessing only
    image = preprocess_image(image)

    if image is None:
        return None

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

    hand_landmarks = results.hand_landmarks[0]

    features = normalize_landmarks(hand_landmarks)

    if len(features) != NUMBER_OF_FEATURES:
        return None

    return features


# ==========================================
# 6. PROCESS DATASET SPLIT
# ==========================================

def process_dataset_split(split_name, detector):

    split_dir = DATASET_DIR / split_name

    if not split_dir.exists():

        raise FileNotFoundError(
            f"Dataset split not found: {split_dir}"
        )

    output_file = OUTPUT_DIR / (
        f"{split_name}_features_conf_{DETECTION_CONFIDENCE:.1f}.csv"
    )

    features_list = []
    labels_list = []

    class_statistics = defaultdict(
        lambda: {
            "total": 0,
            "successful": 0,
            "failed": 0
        }
    )

    failed_images = []

    image_paths = []

    # Collect selected alphabet images
    for label in SELECTED_LABELS:

        class_dir = split_dir / label

        if not class_dir.exists():

            print(f"Warning: Missing class folder: {label}")

            continue

        for image_path in class_dir.glob("*.jpg"):

            image_paths.append(
                (image_path, label)
            )

    print(f"\nProcessing {split_name} dataset...")

    print("Total images:", len(image_paths))

    for image_path, label in tqdm(

        image_paths,

        desc=f"Extracting {split_name}"

    ):

        class_statistics[label]["total"] += 1

        try:

            features = extract_features(
                image_path,
                detector
            )

            if features is None:

                class_statistics[label]["failed"] += 1

                failed_images.append(
                    str(image_path.relative_to(PROJECT_ROOT))
                )

                continue

            features_list.append(features)

            labels_list.append(label)

            class_statistics[label]["successful"] += 1

        except Exception as error:

            class_statistics[label]["failed"] += 1

            failed_images.append(
                str(image_path.relative_to(PROJECT_ROOT))
            )

            print(
                f"\nError processing {image_path.name}: {error}"
            )

    # ======================================
    # SAVE FEATURES
    # ======================================

    if features_list:

        feature_array = np.asarray(
            features_list,
            dtype=np.float32
        )

        label_array = np.asarray(labels_list)

        headers = (
            ["label"] +
            [
                f"feature_{i}"
                for i in range(NUMBER_OF_FEATURES)
            ]
        )

        with open(
            output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow(headers)

            for label, features in zip(
                label_array,
                feature_array
            ):

                writer.writerow(
                    [label] + features.tolist()
                )

    else:

        print("Warning: No features were extracted.")

    # ======================================
    # CALCULATE STATISTICS
    # ======================================

    total_images = len(image_paths)

    successful_images = len(features_list)

    failed_count = len(failed_images)

    success_rate = (
        successful_images / total_images * 100
        if total_images else 0
    )

    class_report = {}

    for label in SELECTED_LABELS:

        stats = class_statistics[label]

        class_rate = (
            stats["successful"] / stats["total"] * 100
            if stats["total"] else 0
        )

        class_report[label] = {

            "total": stats["total"],

            "successful": stats["successful"],

            "failed": stats["failed"],

            "success_rate": round(class_rate, 2)
        }

    # ======================================
    # EXTRACTION REPORT
    # ======================================

    report = {

        "split": split_name,

        "preprocessing": "Original",

        "detection_confidence": DETECTION_CONFIDENCE,

        "num_hands": NUM_HANDS,

        "image_max_dimension": MAX_IMAGE_DIMENSION,

        "total_images": total_images,

        "successful_images": successful_images,

        "failed_images": failed_count,

        "success_rate": round(success_rate, 2),

        "features_per_image": NUMBER_OF_FEATURES,

        "classes": class_report,

        "failed_image_paths": failed_images
    }

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 50)

    print(f"{split_name.upper()} EXTRACTION SUMMARY")

    print("=" * 50)

    print("Preprocessing: Original")

    print("Detection confidence:", DETECTION_CONFIDENCE)

    print("Total images:", total_images)

    print("Successfully detected:", successful_images)

    print("Failed detections:", failed_count)

    print(f"Success rate: {success_rate:.2f}%")

    print("\nAlphabet-wise results:")

    for label, stats in class_report.items():

        print(
            f"{label}: "
            f"{stats['successful']}/{stats['total']} "
            f"({stats['success_rate']}%)"
        )

    print("\nSaved features:", output_file)

    return report


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 55)

    print("     ASL FEATURE EXTRACTION SYSTEM")

    print("=" * 55)

    print("Detection confidence:", DETECTION_CONFIDENCE)

    print("Preprocessing: Original")

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"MediaPipe model missing: {MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    detector = create_detector()

    all_reports = []

    try:

        for split_name in ["train", "test"]:

            report = process_dataset_split(
                split_name,
                detector
            )

            all_reports.append(report)

    finally:

        detector.close()

    # Save a separate report for confidence 0.1
    report_path = OUTPUT_DIR / (
        f"extraction_report_conf_{DETECTION_CONFIDENCE:.1f}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_reports,
            file,
            indent=4
        )

    print("\n" + "=" * 55)

    print("FEATURE EXTRACTION COMPLETED!")

    print("=" * 55)

    for report in all_reports:

        print(
            f"{report['split'].upper()}: "
            f"{report['successful_images']} successful, "
            f"{report['failed_images']} failed, "
            f"{report['success_rate']}% success"
        )

    print("\nDetailed report:", report_path)


if __name__ == "__main__":

    main()
