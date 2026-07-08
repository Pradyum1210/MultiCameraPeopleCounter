import numpy as np


class TrackBuffer:
    """
    Collects multiple embeddings for each local track and
    returns a stable averaged embedding (centroid).
    """

    def __init__(
        self,
        min_embeddings=8,
        max_embeddings=20
    ):

        # (camera_id, track_id) -> data
        self.buffer = {}

        self.min_embeddings = min_embeddings
        self.max_embeddings = max_embeddings

    # ---------------------------------------------------------
    # Add embedding
    # ---------------------------------------------------------

    def add_embedding(
        self,
        camera_id,
        track_id,
        embedding,
        crop=None
    ):

        key = (camera_id, track_id)

        if key not in self.buffer:

            self.buffer[key] = {

                "embeddings": [],

                "best_crop": crop,

                "best_area": 0,

                "matched": False
            }

        person = self.buffer[key]

        # Normalize embedding
        embedding = embedding / np.linalg.norm(embedding)

        person["embeddings"].append(embedding)

        # Keep only latest embeddings
        if len(person["embeddings"]) > self.max_embeddings:
            person["embeddings"].pop(0)

        # Store largest crop
        if crop is not None:

            h, w = crop.shape[:2]

            area = h * w

            if area > person["best_area"]:

                person["best_area"] = area

                person["best_crop"] = crop

    # ---------------------------------------------------------
    # Ready?
    # ---------------------------------------------------------

    def ready(self, camera_id, track_id):

        key = (camera_id, track_id)

        if key not in self.buffer:
            return False

        return (
            len(self.buffer[key]["embeddings"])
            >= self.min_embeddings
        )

    # ---------------------------------------------------------
    # Average Embedding
    # ---------------------------------------------------------

    def get_embedding(
        self,
        camera_id,
        track_id
    ):

        key = (camera_id, track_id)

        if key not in self.buffer:
            return None

        embeddings = np.array(
            self.buffer[key]["embeddings"]
        )

        centroid = np.mean(
            embeddings,
            axis=0
        )

        centroid /= np.linalg.norm(centroid)

        return centroid

    # ---------------------------------------------------------
    # Best Crop
    # ---------------------------------------------------------

    def get_best_crop(
        self,
        camera_id,
        track_id
    ):

        key = (camera_id, track_id)

        if key not in self.buffer:
            return None

        return self.buffer[key]["best_crop"]

    # ---------------------------------------------------------
    # Matched?
    # ---------------------------------------------------------

    def is_matched(
        self,
        camera_id,
        track_id
    ):

        key = (camera_id, track_id)

        if key not in self.buffer:
            return False

        return self.buffer[key]["matched"]

    # ---------------------------------------------------------
    # Mark Matched
    # ---------------------------------------------------------

    def mark_matched(
        self,
        camera_id,
        track_id
    ):

        key = (camera_id, track_id)

        if key in self.buffer:

            self.buffer[key]["matched"] = True

    # ---------------------------------------------------------
    # Remove Track
    # ---------------------------------------------------------

    def remove_track(
        self,
        camera_id,
        track_id
    ):

        key = (camera_id, track_id)

        if key in self.buffer:

            del self.buffer[key]

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------

    def reset(self):

        self.buffer.clear()

    # ---------------------------------------------------------
    # Debug
    # ---------------------------------------------------------

    def print_status(self):

        print("\n========== TRACK BUFFER ==========")

        for key, person in self.buffer.items():

            print(
                f"{key} -> "
                f"{len(person['embeddings'])} embeddings | "
                f"Matched = {person['matched']}"
            )

        print("=================================\n")