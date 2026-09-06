"""
Body-landmark tracking for the location half of the feature vector.

WHY A SEPARATE MODULE:
The same reasoning as lgja_features.py - the capture loop now lives in three
places (02_data_collector.py, 04_realtime_translator.py, app.py) and all three
must run Pose identically, or clips get recorded against one definition of
"where the hands are" and classified against another.

WHY NOT HOLISTIC:
Holistic runs hands and pose in one graph, but it runs pose on EVERY frame.
Measured on identical frames, one model per process:

    Hands        18.4 ms
    Pose (lite)  14.5 ms
    Holistic     31.5 ms

The body moves far more slowly than the fingers, so pose does not need to run
every frame. Hands every frame + Pose every 3rd frame costs 18.4 + 14.5/3 =
23.2 ms, comfortably inside the ~33 ms budget of a 30 fps camera, where
Holistic at 31.5 ms sits on the edge and risks dropping frames. Between pose
runs the last known body position is reused, which is accurate because
shoulders barely move within 100 ms.
"""

import mediapipe.python.solutions.pose as mp_pose

import config


class PoseTracker:
    """
    Runs MediaPipe Pose every Nth frame and reuses the last result in between.

    Becomes a no-op (always returns None, loads no model, costs nothing) when
    config.USE_BODY_ANCHOR is False, so the hands-only schema is unaffected.
    """

    def __init__(self, every_n_frames=None):
        self.enabled = getattr(config, "USE_BODY_ANCHOR", False)
        self.every_n = every_n_frames or getattr(config, "POSE_EVERY_N_FRAMES", 3)
        self._frame_i = 0
        self._last = None
        self._pose = None
        if self.enabled:
            self._pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=0,          # "lite" - see timings above
                smooth_landmarks=True,
                min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
            )

    def get(self, rgb_frame):
        """
        Returns pose landmarks for this frame, recomputing only every Nth call.
        rgb_frame must be RGB (the same array already passed to Hands).
        """
        if not self.enabled:
            return None
        if self._frame_i % self.every_n == 0:
            self._last = self._pose.process(rgb_frame).pose_landmarks
        self._frame_i += 1
        return self._last

    def reset(self):
        """Forget the cached body position (call when a recording restarts)."""
        self._last = None
        self._frame_i = 0

    def close(self):
        if self._pose is not None:
            self._pose.close()
            self._pose = None
