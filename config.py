"""
Central configuration for the LGJA (Albanian Sign Language) translator.

Every script imports its settings from here so that the data collector, the
trainer and the real-time/website inference paths can never drift out of sync
again (that desync is what silently broke the old pipeline).
"""

import os

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "sequences")
INDEX_FILE = os.path.join(PROJECT_ROOT, "lgja_sequence_index.csv")

MODEL_FILE = os.path.join(PROJECT_ROOT, "lgja_model.pkl")
LABELS_FILE = os.path.join(PROJECT_ROOT, "lgja_labels.json")
# Out-of-fold cross-validation predictions for the whole dataset. Used by the
# evaluator so its report matches the cross-validated headline number and never
# scores the model on rows it was trained on.
CV_PRED_FILE = os.path.join(PROJECT_ROOT, "lgja_cv_predictions.pkl")

REPORT_TXT = os.path.join(PROJECT_ROOT, "classification_report.txt")
CONFUSION_PNG = os.path.join(PROJECT_ROOT, "confusion_matrix.png")

# Reference clips for the text -> sign (video lookup) direction.
SIGN_CLIPS_DIR = os.path.join(PROJECT_ROOT, "data", "sign_clips")

# --------------------------------------------------------------------------- #
# Camera                                                                       #
# --------------------------------------------------------------------------- #
# 0 = built-in laptop webcam, 1 = external USB camera. Override with the
# LGJA_CAMERA environment variable without editing code:
#   PS>  $env:LGJA_CAMERA = 0 ;  python 04_realtime_translator.py
CAMERA_INDEX = int(os.environ.get("LGJA_CAMERA", "1"))

# cv2.CAP_DSHOW avoids the ~5 s open delay and some resolution bugs on Windows.
USE_DIRECTSHOW = os.name == "nt"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --------------------------------------------------------------------------- #
# MediaPipe Hands                                                              #
# --------------------------------------------------------------------------- #
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6

# --------------------------------------------------------------------------- #
# Sequence model                                                               #
# --------------------------------------------------------------------------- #
# Every recorded sign motion is resampled to exactly this many frames, so a
# fast and a slow performance of the same sign end up the same shape.
# NOTE: your existing 211 clips were recorded at 15. Keep this at 15 until you
# re-collect in Phase B, then bump to 30 for finer motion detail.
SEQUENCE_LENGTH = 15

# Per-frame feature vector length (2 hands x 21 landmarks x 3 coords).
# Defined in lgja_features.TOTAL_FEATURES - kept here only for reference.
FRAME_FEATURES = 126

# Real-time inference behaviour
PREDICT_EVERY_N_FRAMES = 3          # run the model every N frames, not every frame
CONFIDENCE_THRESHOLD = 0.60         # below this -> "not sure", ignore
SMOOTHING_WINDOW = 7                # majority vote over the last N predictions
MIN_FRAMES_PER_GESTURE = 6          # ignore blips shorter than this
WORD_COOLDOWN_FRAMES = 20           # don't add the same word twice within this many frames

# Label used for "no sign / resting / random movement".
BACKGROUND_LABEL = "Background"
