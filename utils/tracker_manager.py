class TrackManager:
    """
    Handles local track caching for every camera.

    Camera 1 Track 5  ---> Global ID 1
    Camera 2 Track 8  ---> Global ID 1

    Also removes old tracks after a timeout.
    """

    def __init__(self, timeout=100):

        self.track_cache = {}
        self.last_seen = {}
        self.timeout = timeout

    # --------------------------------------------------

    def has_track(self, camera_id, track_id):

        return (camera_id, track_id) in self.track_cache

    # --------------------------------------------------

    def get_global_id(self, camera_id, track_id):

        return self.track_cache[(camera_id, track_id)]

    # --------------------------------------------------

    def register_track(
        self,
        camera_id,
        track_id,
        global_id,
        frame_number
    ):

        key = (camera_id, track_id)

        self.track_cache[key] = global_id

        self.last_seen[key] = frame_number

    # --------------------------------------------------

    def update_track(
        self,
        camera_id,
        track_id,
        frame_number
    ):

        key = (camera_id, track_id)

        if key in self.last_seen:

            self.last_seen[key] = frame_number

    # --------------------------------------------------

    def cleanup(self, frame_number):

        expired = []

        for key, last in self.last_seen.items():

            if frame_number - last > self.timeout:

                expired.append(key)

        for key in expired:

            if key in self.track_cache:
                del self.track_cache[key]

            del self.last_seen[key]

    # --------------------------------------------------

    def reset(self):

        self.track_cache.clear()

        self.last_seen.clear()

    # --------------------------------------------------

    def total_tracks(self):

        return len(self.track_cache)