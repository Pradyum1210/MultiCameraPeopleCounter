import numpy as np

from utils.visualization import Visualizer


class FrameProcessor:

    def __init__(
            self,
            reid,
            database,
            counter,
            track_manager,
            track_buffer
    ):

        self.reid = reid
        self.database = database
        self.counter = counter
        self.track_manager = track_manager
        self.track_buffer = track_buffer

        self.MIN_WIDTH = 50
        self.MIN_HEIGHT = 100

    # ==========================================================
    # Process One Camera
    # ==========================================================

    def process(
            self,
            frame,
            detections,
            camera_id,
            frame_number
    ):

        for det in detections:

            track_id = det["track_id"]
            bbox = det["bbox"]
            confidence = det["confidence"]
            crop = det["crop"]

            x1, y1, x2, y2 = bbox

            width = x2 - x1
            height = y2 - y1

            if width < self.MIN_WIDTH or height < self.MIN_HEIGHT:
                continue

            # ----------------------------------------
            # Already has Global ID
            # ----------------------------------------

            if self.track_manager.has_track(camera_id, track_id):

                global_id = self.track_manager.get_global_id(
                    camera_id,
                    track_id
                )

                self.track_manager.update_track(
                    camera_id,
                    track_id,
                    frame_number
                )

            else:

                embedding = self.reid.extract_feature(crop)

                if embedding is None:
                    continue

                # ----------------------------------------
                # Store embedding
                # ----------------------------------------

                self.track_buffer.add_embedding(
                    camera_id,
                    track_id,
                    embedding,
                    crop
                )

                # ----------------------------------------
                # Wait until enough embeddings collected
                # ----------------------------------------

                if not self.track_buffer.ready(
                        camera_id,
                        track_id):

                    Visualizer.draw_person(
                        frame,
                        bbox,
                        "Loading...",
                        confidence
                    )

                    continue

                # ----------------------------------------
                # Already matched?
                # ----------------------------------------

                if self.track_buffer.is_matched(
                        camera_id,
                        track_id):

                    continue

                # ----------------------------------------
                # Average Embedding
                # ----------------------------------------

                avg_embedding = self.track_buffer.get_embedding(
                    camera_id,
                    track_id
                )

                # ----------------------------------------
                # Assign Global ID
                # ----------------------------------------

                global_id = self.database.assign_global_id(
                    camera_id,
                    track_id,
                    avg_embedding
                )

                self.track_manager.register_track(
                    camera_id,
                    track_id,
                    global_id,
                    frame_number
                )

                self.track_buffer.mark_matched(
                    camera_id,
                    track_id
                )

            # ----------------------------------------
            # Counter
            # ----------------------------------------

            self.counter.update(
                global_id,
                camera_id
            )

            # ----------------------------------------
            # Draw
            # ----------------------------------------

            Visualizer.draw_person(
                frame,
                bbox,
                global_id,
                confidence
            )

        # ----------------------------------------
        # Statistics
        # ----------------------------------------

        Visualizer.draw_statistics(
            frame,
            camera_id,
            self.counter.total_unique_people(),
            self.counter.camera_people(camera_id)
        )

        return frame