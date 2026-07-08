import os
import pickle
import numpy as np

from utils.config import DATABASE_PATH, SIMILARITY_THRESHOLD


class PersonDatabase:

    def __init__(self):

        self.people = {}

        self.track_to_global = {}

        self.next_global_id = 1

        self.load_database()

    # =====================================================
    # Normalize
    # =====================================================

    def normalize(self, embedding):

        embedding = np.asarray(embedding, dtype=np.float32)

        norm = np.linalg.norm(embedding)

        if norm == 0:
            return embedding

        return embedding / norm

    # =====================================================
    # Cosine Similarity
    # =====================================================

    def cosine_similarity(self, emb1, emb2):

        emb1 = self.normalize(emb1)

        emb2 = self.normalize(emb2)

        return float(np.dot(emb1, emb2))

    # =====================================================
    # Find Best Match
    # =====================================================

    def find_match(self, embedding):

        best_id = None
        best_score = -1

        embedding = self.normalize(embedding)

        for global_id, person in self.people.items():

            score = self.cosine_similarity(
                embedding,
                person["centroid"]
            )

            if score > best_score:

                best_score = score

                best_id = global_id

        if best_score >= SIMILARITY_THRESHOLD:

            return best_id

        return None

    # =====================================================
    # Update Existing Person
    # =====================================================

    def update_person(
        self,
        global_id,
        embedding
    ):

        person = self.people[global_id]

        embedding = self.normalize(embedding)

        person["count"] += 1

        alpha = 0.30

        person["centroid"] = self.normalize(

            alpha * embedding +

            (1 - alpha) * person["centroid"]

        )

    # =====================================================
    # Assign Global ID
    # =====================================================

    def assign_global_id(
        self,
        camera_id,
        track_id,
        embedding
    ):

        key = (camera_id, track_id)

        if key in self.track_to_global:

            return self.track_to_global[key]

        global_id = self.find_match(embedding)

        if global_id is not None:

            self.track_to_global[key] = global_id

            self.update_person(
                global_id,
                embedding
            )

            return global_id

        # --------------------------
        # New Person
        # --------------------------

        global_id = self.next_global_id

        self.people[global_id] = {

            "centroid": self.normalize(
                embedding
            ),

            "count": 1

        }

        self.track_to_global[key] = global_id

        self.next_global_id += 1

        return global_id

    # =====================================================
    # Statistics
    # =====================================================

    def total_people(self):

        return len(self.people)

    # =====================================================
    # Save
    # =====================================================

    def save_database(self):

        os.makedirs(
            os.path.dirname(DATABASE_PATH),
            exist_ok=True
        )

        with open(DATABASE_PATH, "wb") as f:

            pickle.dump(
                {
                    "people": self.people,
                    "track_to_global": self.track_to_global,
                    "next_global_id": self.next_global_id
                },
                f
            )

    # =====================================================
    # Load
    # =====================================================

    def load_database(self):

        if not os.path.exists(DATABASE_PATH):
            return

        with open(DATABASE_PATH, "rb") as f:

            data = pickle.load(f)

            self.people = data.get(
                "people",
                {}
            )

            self.track_to_global = data.get(
                "track_to_global",
                {}
            )

            self.next_global_id = data.get(
                "next_global_id",
                1
            )

    # =====================================================
    # Reset
    # =====================================================

    def clear_database(self):

        self.people.clear()

        self.track_to_global.clear()

        self.next_global_id = 1

        self.save_database()