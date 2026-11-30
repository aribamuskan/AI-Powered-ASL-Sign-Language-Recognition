
import cv2
import mediapipe as mp
import csv
import random
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "raw" / "test" / "O"
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

REPORT_PATH = BASE_DIR / "dataset" / "processed" / "O_confidence_results.csv"

# Confidence thresholds
THRESHOLDS = [0.1, 0.2, 0.3, 0.5]

# Select same 20 images for fair comparison
image_paths = list(DATASET_DIR.glob("*"))

random.seed(42)
random.shuffle(image_paths)

image_paths = image_paths[:20]

if not image_paths:
    raise FileNotFoundError("No O images found in test dataset!")

print("\n========================================")
print(" O LETTER CONFIDENCE EXPERIMENT")
print("========================================")

print(f"Images selected: {len(image_paths)}")
print(f"Thresholds: {THRESHOLDS}")

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

experiment_results = []

for threshold in THRESHOLDS:

    print(f"\nTesting confidence threshold: {threshold}")

    detected_count = 0
    failed_count = 0

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=threshold,
        min_hand_presence_confidence=threshold
    )

    with HandLandmarker.create_from_options(options) as landmarker:

        for index, image_path in enumerate(image_paths, start=1):

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not read: {image_path.name}")
                continue

            rgb_image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_image
            )

            result = landmarker.detect(mp_image)

            if result.hand_landmarks:
                status = "DETECTED"
                detected_count += 1
            else:
                status = "NOT DETECTED"
                failed_count += 1

            experiment_results.append([
                threshold,
                image_path.name,
                status
            ])

            print(
                f"{index}/20 | "
                f"{image_path.name} | {status}"
            )

    total = detected_count + failed_count

    detection_rate = (
        detected_count / total * 100
        if total > 0 else 0
    )

    print("----------------------------------------")
    print(f"Threshold: {threshold}")
    print(f"Detected: {detected_count}")
    print(f"Failed: {failed_count}")
    print(f"Detection Rate: {detection_rate:.2f}%")
    print("----------------------------------------")

# Save detailed results
with open(REPORT_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Confidence Threshold",
        "Image Name",
        "Detection Status"
    ])

    writer.writerows(experiment_results)

# Final summary
print("\n========================================")
print(" FINAL EXPERIMENT SUMMARY")
print("========================================")

for threshold in THRESHOLDS:

    threshold_results = [
        row for row in experiment_results
        if row[0] == threshold
    ]

    detected = sum(
        1 for row in threshold_results
        if row[2] == "DETECTED"
    )

    total = len(threshold_results)

    rate = detected / total * 100 if total else 0

    print(
        f"Threshold {threshold}: "
        f"{detected}/{total} detected "
        f"({rate:.2f}%)"
    )

print("\nReport saved at:")
print(REPORT_PATH)

print("\nEXPERIMENT COMPLETED!")
