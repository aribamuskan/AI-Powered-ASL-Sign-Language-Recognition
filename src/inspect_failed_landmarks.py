
import cv2
import csv
import random
import mediapipe as mp
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "test"

RESULTS_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "selective_preprocessing_results.csv"
)

MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "landmark_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LETTERS = ["N", "O"]

THRESHOLDS = [0.1, 0.3, 0.5]

SAMPLES_PER_CATEGORY = 2

RANDOM_SEED = 42

# ==========================================
# MEDIAPIPE SETUP
# ==========================================

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

VisionRunningMode = mp.tasks.vision.RunningMode

# 21 hand landmarks connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ==========================================
# PREPROCESSING
# ==========================================

def resize_image(image):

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

    return image


def apply_clahe(image):

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

def load_results():

    records = []

    with open(
        RESULTS_CSV,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            row["original_detected"] = (
                row["original_detected"].lower() == "true"
            )

            row["clahe_detected"] = (
                row["clahe_detected"].lower() == "true"
            )

            records.append(row)

    return records


# ==========================================
# SELECT FIXED IMAGE SAMPLES
# ==========================================

def select_samples(records):

    random.seed(RANDOM_SEED)

    selected = defaultdict(list)

    for letter in LETTERS:

        letter_records = [
            row for row in records
            if row["letter"] == letter
        ]

        categories = {
            "both_failed": [
                row for row in letter_records
                if not row["original_detected"]
                and not row["clahe_detected"]
            ],

            "original_only_failed": [
                row for row in letter_records
                if not row["original_detected"]
                and row["clahe_detected"]
            ],

            "clahe_only_failed": [
                row for row in letter_records
                if row["original_detected"]
                and not row["clahe_detected"]
            ],

            "both_detected": [
                row for row in letter_records
                if row["original_detected"]
                and row["clahe_detected"]
            ]
        }

        for category, images in categories.items():

            random.shuffle(images)

            selected[letter].extend([
                (category, row)
                for row in images[:SAMPLES_PER_CATEGORY]
            ])

    return selected


# ==========================================
# DRAW LANDMARKS
# ==========================================

def draw_landmarks(image, hand_landmarks):

    output = image.copy()

    height, width = output.shape[:2]

    points = []

    for landmark in hand_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Draw connections
    for start, end in HAND_CONNECTIONS:

        cv2.line(
            output,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw landmark points
    for index, (x, y) in enumerate(points):

        cv2.circle(
            output,
            (x, y),
            4,
            (0, 0, 255),
            -1
        )

    return output


# ==========================================
# RUN MEDIAPIPE DETECTION
# ==========================================

def detect_and_draw(image, confidence):

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence
    )

    with HandLandmarker.create_from_options(options) as landmarker:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

    detected = len(result.hand_landmarks) > 0

    if detected:

        output = draw_landmarks(
            image,
            result.hand_landmarks[0]
        )

        handedness_score = None

        if result.handedness and result.handedness[0]:
            handedness_score = (
                result.handedness[0][0].score
            )

    else:

        output = image.copy()
        handedness_score = None

    return output, detected, handedness_score


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    print("\nLoading experiment results...")

    records = load_results()

    selected = select_samples(records)

    report = []

    print("\nStarting Landmark Inspection...\n")

    for letter in LETTERS:

        print(f"\nProcessing Letter: {letter}")

        letter_samples = selected[letter]

        fig, axes = plt.subplots(
            len(letter_samples),
            6,
            figsize=(22, max(8, len(letter_samples) * 3))
        )

        if len(letter_samples) == 1:
            axes = np.expand_dims(axes, axis=0)

        fig.suptitle(
            f"ASL Letter {letter} - MediaPipe Landmark Inspection",
            fontsize=17,
            fontweight="bold"
        )

        for row_index, (category, record) in enumerate(letter_samples):

            image_path = (
                DATASET_PATH
                / letter
                / record["image"]
            )

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            image = resize_image(image)

            clahe_image = apply_clahe(image)

            images_to_test = {
                "Original": image,
                "CLAHE": clahe_image
            }

            column_index = 0

            for threshold in THRESHOLDS:

                for method, source_image in images_to_test.items():

                    result_image, detected, score = detect_and_draw(
                        source_image,
                        threshold
                    )

                    result_rgb = cv2.cvtColor(
                        result_image,
                        cv2.COLOR_BGR2RGB
                    )

                    axes[row_index, column_index].imshow(
                        result_rgb
                    )

                    status = (
                        "DETECTED"
                        if detected
                        else "NOT DETECTED"
                    )

                    axes[row_index, column_index].set_title(
                        f"{method}\n"
                        f"Threshold: {threshold}\n"
                        f"{status}",
                        fontsize=8
                    )

                    axes[row_index, column_index].axis("off")

                    report.append({
                        "letter": letter,
                        "image": record["image"],
                        "category": category,
                        "method": method,
                        "threshold": threshold,
                        "detected": detected,
                        "handedness_score": score
                    })

                    column_index += 1

            print(
                f"{letter}: {record['image']} | {category}"
            )

        column_titles = [
            "Original 0.1",
            "CLAHE 0.1",
            "Original 0.3",
            "CLAHE 0.3",
            "Original 0.5",
            "CLAHE 0.5"
        ]

        for column, title in enumerate(column_titles):
            axes[0, column].set_xlabel(
                title,
                fontsize=8
            )

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        output_path = (
            OUTPUT_DIR
            / f"{letter}_landmark_inspection.jpg"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved: {output_path}")

    # ======================================
    # SAVE CSV REPORT
    # ======================================

    csv_path = OUTPUT_DIR / "landmark_inspection_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "letter",
                "image",
                "category",
                "method",
                "threshold",
                "detected",
                "handedness_score"
            ]
        )

        writer.writeheader()
        writer.writerows(report)

    # ======================================
    # SUMMARY
    # ======================================

    print("\n========== EXPERIMENT SUMMARY ==========")

    for letter in LETTERS:

        letter_results = [
            row for row in report
            if row["letter"] == letter
        ]

        detected_count = sum(
            row["detected"]
            for row in letter_results
        )

        print(
            f"{letter}: "
            f"{detected_count}/{len(letter_results)} "
            f"detections across all conditions"
        )

    print("\n========================================")
    print("LANDMARK INSPECTION COMPLETED!")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"CSV report: {csv_path}")
    print("========================================")


if __name__ == "__main__":

    main()
