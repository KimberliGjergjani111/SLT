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
# 0 = lite (much faster on CPU, fine for landmarks), 1 = full. Use 0 for
# real-time on a laptop; the data collector can stay on whatever you trained with.
HAND_MODEL_COMPLEXITY = 0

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

# How a resampled (SEQUENCE_LENGTH, FRAME_FEATURES) motion becomes the model
# input vector:
#   "raw"        -> flatten all frames (SEQUENCE_LENGTH * FRAME_FEATURES). Robust
#                   to imperfect live segmentation; this is the proven baseline.
#   "trajectory" -> start/end/velocity/path summary (4 * FRAME_FEATURES). Lower
#                   dimensional, but fragile at live sign boundaries. Phase B.
#   "both"       -> concatenate the two.
FEATURE_MODE = "raw"

# --------------------------------------------------------------------------- #
# Real-time inference behaviour                                                #
# --------------------------------------------------------------------------- #
# The live translator uses SEGMENT-then-classify (the same boundary logic the
# data was recorded with): collect frames while the hand is signing, then make
# ONE prediction when the sign ends. This is far more stable than predicting
# continuously on a sliding window - no flickering between labels.
#
# A sign ends when EITHER the hand leaves the frame, OR the hand goes still
# (you can keep it up and just pause between signs).

MIN_FRAMES_PER_GESTURE   = 6     # ignore motions shorter than this (blips)
MAX_FRAMES_PER_GESTURE   = 60    # safety cap on a single motion buffer
HAND_ABSENT_FRAMES       = 4     # hand gone this many frames -> sign finished
STILL_FRAMES             = 7     # hand barely moving this many frames -> finished
STILL_EPS                = 0.014 # mean per-frame landmark change below this = "still"
MOTION_TRIM_FRAC         = 0.12  # drop this fraction off each end (hand entering/leaving)
FINALIZE_DEBOUNCE_FRAMES = 8     # min frames between two committed signs

# Acceptance test for a finished motion. BOTH must pass, or it is rejected as
# "?" / background and nothing is added to the sentence:
ACCEPT_THRESHOLD = 0.55   # top class probability must be at least this
MARGIN_THRESHOLD = 0.18   # (top prob - 2nd prob) must be at least this
                          # -> an unknown sign makes the model "torn" (small margin)

# Kept for reference / the old sliding-window path
CONFIDENCE_THRESHOLD = ACCEPT_THRESHOLD
PREDICT_EVERY_N_FRAMES = 4
SMOOTHING_WINDOW = 5
WORD_COOLDOWN_FRAMES = 15

# Label used for "no sign / resting / random movement".
BACKGROUND_LABEL = "Background"
