from ultralytics import YOLO
from utils.config import MODEL_PATH, PERSON_CLASS_ID


class PersonDetector:
    def __init__(self):
        """
        YOLOv8 Detector + ByteTrack Tracker
        """
        self.model = YOLO(MODEL_PATH)

    def track(self, frame):
        """
        Detect and Track persons.

        Returns:
        [
            {
                "track_id": int,
                "bbox": (x1, y1, x2, y2),
                "confidence": float,
                "crop": ndarray
            }
        ]
        """

        detections = []

        results = self.model.track(
            source=frame,
            persist=True,          # Keep tracks across frames
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS_ID],
            verbose=False
        )

        if len(results) == 0:
            return detections

        result = results[0]

        if result.boxes is None:
            return detections

        for box in result.boxes:

            # Skip if tracker hasn't assigned an ID yet
            if box.id is None:
                continue

            track_id = int(box.id.item())

            confidence = float(box.conf.item())

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Keep coordinates inside image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            crop = frame[y1:y2, x1:x2]

            detections.append({
                "track_id": track_id,
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
                "crop": crop
            })

        return detections