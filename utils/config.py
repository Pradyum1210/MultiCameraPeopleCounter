import os

# ======================================================
# Project Paths
# ======================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8s.pt")

CAMERA_1 = os.path.join(BASE_DIR, "videos", "video1.mp4")
CAMERA_2 = os.path.join(BASE_DIR, "videos", "video2.mp4")

DATABASE_PATH = os.path.join(BASE_DIR, "database", "person_db.pkl")

# ======================================================
# YOLO Settings
# ======================================================

CONFIDENCE_THRESHOLD = 0.40
PERSON_CLASS_ID = 0

# ======================================================
# ReID Settings
# ======================================================

SIMILARITY_THRESHOLD = 0.75

# ======================================================
# Display Settings
# ======================================================

WINDOW_NAME_1 = "Camera 1"
WINDOW_NAME_2 = "Camera 2"

FONT_SCALE = 0.7
FONT_THICKNESS = 2
BOX_THICKNESS = 2

# ======================================================
# Colors (BGR)
# ======================================================

GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)