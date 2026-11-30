import cv2
import mediapipe as mp

from pathlib import Path
from tqdm import tqdm
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "raw" / "train"
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

LABELS = [
    chr(i)
    for i in range(ord("A"), ord("Z") + 1)
    if chr(i) not in ["J", "Z"]
]

CONFIDENCE_LEVELS = [0.3, 0.5, 0.7]

SAMPLES_PER_CLASS = 20


def create_detector(confidence):

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence
    )

    return vision.HandLandmarker.create_from_options(options)


def main():

    print("\nASL DETECTION CONFIDENCE COMPARISON")
    print("=" * 50)

    image_paths = []

    for label in LABELS:

        folder = DATASET_DIR / label

        images = sorted(folder.glob("*.jpg"))[:SAMPLES_PER_CLASS]

        image_paths.extend(images)

    print("Total sample images:", len(image_paths))

    results_summary = []

    for confidence in CONFIDENCE_LEVELS:

        detector = create_detector(confidence)

        detected = 0

        print(f"\nTesting confidence: {confidence}")

        try:

            for image_path in tqdm(image_paths):

                image = cv2.imread(str(image_path))

                if image is None:
                    continue

                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = detector.detect(mp_image)

                if result.hand_landmarks:
                    detected += 1

        finally:
            detector.close()

        total = len(image_paths)

        rate = (detected / total) * 100 if total else 0

        results_summary.append(
            (confidence, detected, total, rate)
        )

    print("\n" + "=" * 65)
    print("FINAL CONFIDENCE COMPARISON")
    print("=" * 65)

    for confidence, detected, total, rate in results_summary:

        print(
            f"Confidence: {confidence} | "
            f"Detected: {detected}/{total} | "
            f"Success Rate: {rate:.2f}%"
        )

    print("\nTest completed!")


if __name__ == "__main__":
    main()