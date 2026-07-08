import cv2
import numpy as np

from utils.detector import PersonDetector
from utils.reid import PersonReID
from utils.database import PersonDatabase
from utils.counter import GlobalCounter
from utils.tracker_manager import TrackManager
from utils.processor import FrameProcessor
from utils.track_buffer import TrackBuffer

from utils.config import (
    CAMERA_1,
    CAMERA_2,
)
track_buffer = TrackBuffer(
    min_embeddings=5,
    max_embeddings=15
)

# ============================================================
# Initialize Models
# ============================================================

print("=" * 60)
print("Initializing Multi Camera Person Re-Identification")
print("=" * 60)

print("[INFO] Loading YOLO Detector...")
detector = PersonDetector()

print("[INFO] Loading Person ReID Model...")
reid = PersonReID()

print("[INFO] Loading Person Database...")
database = PersonDatabase()

print("[INFO] Initializing Counter...")
counter = GlobalCounter()

print("[INFO] Initializing Track Manager...")
track_manager = TrackManager(timeout=100)

print("[INFO] Initializing Frame Processor...")
processor = FrameProcessor(
    reid=reid,
    database=database,
    counter=counter,
    track_manager=track_manager,
    track_buffer=track_buffer
)

print("[INFO] Opening Cameras...")

cap1 = cv2.VideoCapture(CAMERA_1)
cap2 = cv2.VideoCapture(CAMERA_2)

if not cap1.isOpened():
    raise Exception(f"Cannot open camera/video: {CAMERA_1}")

if not cap2.isOpened():
    raise Exception(f"Cannot open camera/video: {CAMERA_2}")

# ============================================================
# Display Settings
# ============================================================

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

WINDOW_NAME = "Multi Camera Person Re-Identification"

# ============================================================
# Frame Counter
# ============================================================

frame_number = 0

print("\nSystem Started Successfully!")
print("Press 'q' to Quit")
print("Press 'r' to Reset Database\n")

# ============================================================
# Main Processing Loop
# ============================================================

while True:

    # --------------------------------------------------------
    # Read Frames
    # --------------------------------------------------------

    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1:
        print("[INFO] Camera 1 finished.")
        break

    if not ret2:
        print("[INFO] Camera 2 finished.")
        break

    frame_number += 1

    # --------------------------------------------------------
    # Run YOLO Tracking (ONLY ONCE PER CAMERA)
    # --------------------------------------------------------

    detections_cam1 = detector.track(frame1)

    detections_cam2 = detector.track(frame2)

    # --------------------------------------------------------
    # Process Camera 1
    # --------------------------------------------------------

    frame1 = processor.process(
        frame=frame1,
        detections=detections_cam1,
        camera_id=1,
        frame_number=frame_number
    )

    # --------------------------------------------------------
    # Process Camera 2
    # --------------------------------------------------------

    frame2 = processor.process(
        frame=frame2,
        detections=detections_cam2,
        camera_id=2,
        frame_number=frame_number
    )

    # --------------------------------------------------------
    # Cleanup Old Tracks
    # --------------------------------------------------------

    track_manager.cleanup(frame_number)

    # --------------------------------------------------------
    # Resize Frames
    # --------------------------------------------------------

    frame1 = cv2.resize(
        frame1,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    frame2 = cv2.resize(
        frame2,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT)
    )

    # --------------------------------------------------------
    # Combine Both Frames
    # --------------------------------------------------------

    combined_frame = np.hstack((frame1, frame2))

    # --------------------------------------------------------
    # Show Output
    # --------------------------------------------------------

    cv2.imshow(
        WINDOW_NAME,
        combined_frame
    )

    # --------------------------------------------------------
    # Keyboard Controls
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        print("[INFO] Exiting...")
        break

    # Reset Database
    elif key == ord("r"):

        print("[INFO] Resetting Database...")

        database.clear_database()

        counter.reset()

        track_manager.reset()

        track_buffer.reset()

        print("[INFO] Database Reset Complete.")

# ============================================================
# Cleanup
# ============================================================

print("\n" + "=" * 60)
print("Shutting Down System...")
print("=" * 60)

print(f"Total Unique People Detected : {counter.total_unique_people()}")

print("\nSaving Database...")
database.save_database()

print("Releasing Cameras...")
cap1.release()
cap2.release()

print("Closing Windows...")
cv2.destroyAllWindows()

print("Done.")
print("=" * 60)