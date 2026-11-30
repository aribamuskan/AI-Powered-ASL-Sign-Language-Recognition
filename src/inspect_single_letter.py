
import cv2
import mediapipe as mp
import csv
import random
import time
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "raw" / "test" / "O"
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

REPORT_PATH = BASE_DIR / "dataset" / "processed" / "O_detection_report.csv"

# MediaPipe Tasks API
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
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)

# Select 20 random O images
image_paths = list(DATASET_DIR.glob("*"))

random.seed(42)
random.shuffle(image_paths)
image_paths = image_paths[:20]

results_data = []

detected_count = 0
failed_count = 0

print("\n====================================")
print(" AUTOMATIC O LETTER DETECTION TEST")
print("====================================")
print(f"Images selected: {len(image_paths)}")

with HandLandmarker.create_from_options(options) as landmarker:

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"{index}. Could not read: {image_path.name}")
            continue

        height, width, _ = image.shape

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        result = landmarker.detect(mp_image)

        display_image = image.copy()

        if result.hand_landmarks:

            detected_count += 1
            status = "DETECTED"
            color = (0, 255, 0)

            for hand_landmarks in result.hand_landmarks:

                for connection in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:

                    start = hand_landmarks[connection.start]
                    end = hand_landmarks[connection.end]

                    cv2.line(
                        display_image,
                        (
                            int(start.x * width),
                            int(start.y * height)
                        ),
                        (
                            int(end.x * width),
                            int(end.y * height)
                        ),
                        (255, 0, 0),
                        2
                    )

                for landmark in hand_landmarks:

                    cv2.circle(
                        display_image,
                        (
                            int(landmark.x * width),
                            int(landmark.y * height)
                        ),
                        4,
                        (0, 255, 0),
                        -1
                    )

        else:

            failed_count += 1
            status = "NOT DETECTED"
            color = (0, 0, 255)

        results_data.append([
            image_path.name,
            status
        ])

        cv2.putText(
            display_image,
            f"O | {status}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            display_image,
            f"Image {index}/{len(image_paths)}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        print(f"{index}/20: {image_path.name} - {status}")

        cv2.imshow(
            "Automatic O Detection Inspection",
            display_image
        )

        # Automatically move to next image after 2 seconds
        key = cv2.waitKey(2000) & 0xFF

        if key == ord("q"):
            print("\nInspection stopped by user.")
            break

cv2.destroyAllWindows()

# Save CSV report
with open(REPORT_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Image Name", "Detection Status"])
    writer.writerows(results_data)

# Final report
total = len(results_data)

print("\n====================================")
print(" FINAL DETECTION REPORT")
print("====================================")

print(f"Total inspected: {total}")
print(f"Successfully detected: {detected_count}")
print(f"Failed detections: {failed_count}")

if total > 0:
    print(
        f"Detection rate: "
        f"{(detected_count / total) * 100:.2f}%"
    )

print(f"\nCSV report saved at:\n{REPORT_PATH}")
print("\nINSPECTION COMPLETED!")
