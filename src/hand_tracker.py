import cv2
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


class HandTracker:

    def __init__(self, num_hands=2, detection_confidence=0.5):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Hand Landmarker model not found: {MODEL_PATH}"
            )

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=detection_confidence
        )

        self.detector = vision.HandLandmarker.create_from_options(options)
        self.mp_image = mp.Image
        self.mp_image_format = mp.ImageFormat.SRGB

    def detect_hands(self, frame, timestamp_ms):

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = self.mp_image(
            image_format=self.mp_image_format,
            data=rgb_frame
        )

        results = self.detector.detect_for_video(
            image,
            timestamp_ms
        )

        return results

    def draw_landmarks(self, frame, results):

        height, width, _ = frame.shape

        for hand_landmarks in results.hand_landmarks:

            points = []

            for landmark in hand_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Draw connections between hand landmarks
            for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:

                start = connection.start
                end = connection.end

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 0, 0),
                    2
                )

        return frame

    def close(self):
        self.detector.close()


def main():

    print("Starting ASL Hand Detection...")

    tracker = HandTracker()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Webcam could not be opened.")
        tracker.close()
        return

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = cv2.getTickCount() * 1000 / cv2.getTickFrequency()
            timestamp_ms = int(timestamp_ms)

            results = tracker.detect_hands(
                frame,
                timestamp_ms
            )

            tracker.draw_landmarks(
                frame,
                results
            )

            hand_count = len(results.hand_landmarks)

            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "ASL Hand Detection - Press Q to Exit",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()
        tracker.close()

        print("Hand Detection Stopped.")


if __name__ == "__main__":
    main()