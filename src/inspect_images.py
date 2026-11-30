import cv2
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def create_detector():

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3
    )

    return vision.HandLandmarker.create_from_options(options)


def inspect_images():

    detector = create_detector()

    # Select alphabets with low detection rates
    selected_labels = ["A", "B", "D", "E", "G", "T", "W"]

    try:

        for label in selected_labels:

            image_folder = DATASET_DIR / "train" / label

            images = list(image_folder.glob("*.jpg"))[:5]

            print(f"\nInspecting alphabet: {label}")

            for image_path in images:

                image = cv2.imread(str(image_path))

                if image is None:
                    continue

                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image
                )

                results = detector.detect(mp_image)

                hand_count = len(results.hand_landmarks)

                print(
                    f"{image_path.name}: "
                    f"{hand_count} hand(s) detected"
                )

                if hand_count > 0:

                    height, width, _ = image.shape

                    for hand in results.hand_landmarks:

                        for point in hand:

                            x = int(point.x * width)
                            y = int(point.y * height)

                            cv2.circle(
                                image,
                                (x, y),
                                3,
                                (0, 255, 0),
                                -1
                            )

                cv2.putText(
                    image,
                    f"Class: {label} | Hands: {hand_count}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

                cv2.imshow(
                    "ASL Dataset Inspection - Press Any Key",
                    image
                )

                cv2.waitKey(0)

    finally:

        detector.close()
        cv2.destroyAllWindows()

    print("\nImage inspection completed!")


if __name__ == "__main__":
    inspect_images()