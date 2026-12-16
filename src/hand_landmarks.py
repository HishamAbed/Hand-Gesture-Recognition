
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:

    def __init__(self, model_path):
        base_options = python.BaseOptions(
            model_asset_path=model_path
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        self.connections = (
            vision.HandLandmarksConnections.HAND_CONNECTIONS
        )

    def detect(self, frame, timestamp_ms):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        return self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

    def draw(self, frame, result):
        height, width = frame.shape[:2]

        if not result.hand_landmarks:
            return frame

        for index, hand_landmarks in enumerate(result.hand_landmarks):

            points = []

            for landmark in hand_landmarks:
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                points.append((x, y))

            # Draw hand connections
            for connection in self.connections:
                start = connection.start
                end = connection.end

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Draw landmarks
            for point in points:
                cv2.circle(
                    frame,
                    point,
                    5,
                    (0, 0, 255),
                    -1
                )

            # Get handedness information
            if index < len(result.handedness):
                category = result.handedness[index][0]

                hand_name = category.category_name
                hand_score = category.score

                label = f"{hand_name} Hand: {hand_score:.2f}"

                wrist_x, wrist_y = points[0]

                label_x = max(10, min(wrist_x - 50, width - 220))
                label_y = max(30, wrist_y - 20)

                cv2.putText(
                    frame,
                    label,
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

        return frame

    def close(self):
        self.detector.close()
