import cv2

from utils.config import (
    GREEN,
    YELLOW,
    RED,
    WHITE,
    BOX_THICKNESS,
    FONT_SCALE,
    FONT_THICKNESS
)


class Visualizer:

    @staticmethod
    def draw_person(frame, bbox, person_id, confidence):

        x1, y1, x2, y2 = bbox

        # Bounding Box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            GREEN,
            BOX_THICKNESS
        )

        # Global ID
        cv2.putText(
            frame,
            f"ID : {person_id}",
            (x1, y1 - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            YELLOW,
            FONT_THICKNESS
        )

        # Confidence
        cv2.putText(
            frame,
            f"Conf : {confidence:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            GREEN,
            FONT_THICKNESS
        )

    @staticmethod
    def draw_statistics(frame,
                        camera_id,
                        total_people,
                        camera_people):

        cv2.putText(
            frame,
            f"Camera : {camera_id}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            WHITE,
            2
        )

        cv2.putText(
            frame,
            f"Global Unique : {total_people}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            RED,
            2
        )

        cv2.putText(
            frame,
            f"Camera Unique : {camera_people}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            YELLOW,
            2
        )