class GlobalCounter:
    def __init__(self):
        """
        Global unique people counter.
        """

        # Stores all unique person IDs
        self.unique_ids = set()

        # Camera-wise detections
        self.camera_counts = {}

    def update(self, person_id, camera_id):
        """
        Update the counter.

        Args:
            person_id : Global Person ID
            camera_id : Camera Number (1,2,3...)
        """

        # Store unique person
        self.unique_ids.add(person_id)

        # Initialize camera count
        if camera_id not in self.camera_counts:
            self.camera_counts[camera_id] = set()

        # Store person in that camera
        self.camera_counts[camera_id].add(person_id)

    def total_unique_people(self):
        """
        Total unique people across all cameras.
        """
        return len(self.unique_ids)

    def camera_people(self, camera_id):
        """
        Unique people detected in one camera.
        """
        if camera_id not in self.camera_counts:
            return 0

        return len(self.camera_counts[camera_id])

    def get_all_camera_counts(self):
        """
        Returns camera-wise counts.
        """

        result = {}

        for cam in self.camera_counts:
            result[cam] = len(self.camera_counts[cam])

        return result

    def reset(self):
        """
        Reset all counters.
        """

        self.unique_ids.clear()
        self.camera_counts.clear()