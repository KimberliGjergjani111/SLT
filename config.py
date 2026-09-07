"""
Central configuration for the LGJA (Albanian Sign Language) translator.

Every script imports its settings from here so that the data collector, the
trainer and the real-time/website inference paths can never drift out of sync
again (that desync is what silently broke the old pipeline).
"""

import os

# --------------------------------------------------------------------------- #
# Feature schema                                                               #
# --------------------------------------------------------------------------- #
# Defined before the paths below because it SELECTS them: the two schemas keep
# entirely separate datasets, indexes and models, so recordings and models made
# under one can never be mixed with the other.
#   Override per run without editing code (same pattern as LGJA_CAMERA):
#     PS>  $env:LGJA_BODY = 0 ;  python 04_realtime_translator.py
USE_BODY_ANCHOR = os.environ.get("LGJA_BODY", "1").lower() not in ("0", "false", "no")

# Every recorded sign motion is resampled to exactly this many frames, so a
# fast and a slow performance of the same sign end up the same shape. This is
# frames PER SIGN, not a frame rate - the camera still runs at ~30 fps.
#
# 15 vs 30 is a real trade-off, so measure it rather than guessing:
#   30 sees finer motion detail, and the live sliding window then covers a much
#   larger fraction of the sign (a 45-frame sign: 33% at 15, 67% at 30), which
#   narrows the gap between how the model is trained and how it is used.
#   15 reacts sooner - a word can appear after ~1.0 s at 27 fps, versus ~1.56 s
#   at 30 - and keeps the feature count lower against a small dataset.
# Prediction speed is NOT a factor: measured 28.4 ms either way, because a
# RandomForest's cost follows tree depth, not feature count.
#
# Changing this does NOT mean re-filming, as long as raw video was saved:
#   PS>  $env:LGJA_SEQLEN = 30 ;  python reextract_from_video.py
#   PS>  python rebuild_index.py ;  python 03_model_trainer.py
SEQUENCE_LENGTH = int(os.environ.get("LGJA_SEQLEN", "15"))

# Filename suffix keeping each schema's dataset, index and model apart on disk,
# so a 30-frame experiment can never overwrite the 15-frame model.
_SCHEMA = ("_body" if USE_BODY_ANCHOR else "")
if SEQUENCE_LENGTH != 15:
    _SCHEMA += f"_s{SEQUENCE_LENGTH}"

# --------------------------------------------------------------------------- #
# Paths                                                                        #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data", f"sequences{_SCHEMA}")
INDEX_FILE = os.path.join(PROJECT_ROOT, f"lgja_sequence_index{_SCHEMA}.csv")

MODEL_FILE = os.path.join(PROJECT_ROOT, f"lgja_model{_SCHEMA}.pkl")
LABELS_FILE = os.path.join(PROJECT_ROOT, f"lgja_labels{_SCHEMA}.json")
# Out-of-fold cross-validation predictions for the whole dataset. Used by the
# evaluator so its report matches the cross-validated headline number and never
# scores the model on rows it was trained on.
CV_PRED_FILE = os.path.join(PROJECT_ROOT, f"lgja_cv_predictions{_SCHEMA}.pkl")

REPORT_TXT = os.path.join(PROJECT_ROOT, f"classification_report{_SCHEMA}.txt")
CONFUSION_PNG = os.path.join(PROJECT_ROOT, f"confusion_matrix{_SCHEMA}.png")

# Reference clips for the text -> sign (video lookup) direction.
SIGN_CLIPS_DIR = os.path.join(PROJECT_ROOT, "data", "sign_clips")

# Raw video of every recording, kept alongside the .npy feature clips.
# WHY: a .npy stores only the extracted per-frame vector, so ANY change to the
# feature definition (adding the body anchor, a face signal, a different
# SEQUENCE_LENGTH) makes the whole dataset unusable and forces a re-shoot. With
# the video on disk the features can simply be re-extracted offline instead.
# Cost is roughly 0.2-1 MB per clip; data/_raw/ is already in .gitignore.
#   PS>  $env:LGJA_RAW = 0    to switch off
SAVE_RAW_VIDEO = os.environ.get("LGJA_RAW", "1").lower() not in ("0", "false", "no")
RAW_VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "_raw")
MAX_RAW_FRAMES = 300        # ~10 s at 30 fps; guards against runaway memory

# Seconds between pressing SPACE and recording actually starting, so both hands
# can be brought into position first. Counts down on screen; SPACE again during
# the countdown cancels it. Default 0 = recording starts immediately on SPACE.
# Set a value to bring the countdown back.
#   PS>  $env:LGJA_COUNTDOWN = 5
COUNTDOWN_SECONDS = float(os.environ.get("LGJA_COUNTDOWN", "0"))

# WHO recorded a clip, and in WHICH sitting. Recorded per clip so the dataset
# can be split by person rather than at random: training on some signers and
# testing on signers the model has never seen is the only honest measure of
# whether this works for anyone but the person who built it. Random k-fold
# cannot show that - clips of one signer recorded minutes apart are near
# duplicates, so they leak across the split and inflate the score.
# Set once per recording session:
#   PS>  $env:LGJA_SIGNER = 2 ;  $env:LGJA_SESSION = "kitchen-evening"
#   PS>  python 02_data_collector.py
SIGNER_ID = os.environ.get("LGJA_SIGNER", "1")
SESSION_ID = os.environ.get("LGJA_SESSION", "")   # blank -> today's date

# --------------------------------------------------------------------------- #
# Camera                                                                       #
# --------------------------------------------------------------------------- #
# 0 = built-in laptop webcam, 1 = external USB camera. Override with the
# LGJA_CAMERA environment variable without editing code:
#   PS>  $env:LGJA_CAMERA = 0 ;  python 04_realtime_translator.py
CAMERA_INDEX = int(os.environ.get("LGJA_CAMERA", "0"))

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
# SEQUENCE_LENGTH is defined in the Feature schema block at the top of this
# file, because it selects the dataset and model paths along with
# USE_BODY_ANCHOR.

# Body anchor: append each wrist's position relative to the shoulder midpoint
# (divided by shoulder width) to the per-frame vector. The hand block is
# wrist-relative, which pins the wrist to the origin and therefore discards
# both WHERE a sign is made and whether the hand travels through space. Signs
# sharing a handshape but differing in location are indistinguishable without
# this. See lgja_features.extract_body_anchor().
#
# WARNING: this changes the feature schema. Clips recorded with one setting
# cannot be used with the other - .npy files store the per-frame vector, not
# raw video, so switching this means re-recording the dataset.

# Pose is only needed for the body anchor, and the body moves far more slowly
# than the fingers, so it is re-run every Nth frame and reused in between.
# Measured on identical frames, one model per process:
#   Hands 18.4 ms | Pose(lite) 14.5 ms | Holistic(both) 31.5 ms
# Hands every frame + Pose every 3rd = 23.2 ms, which stays inside the 33 ms
# camera budget, where Holistic (31.5 ms) sits on the edge of dropping frames.
POSE_EVERY_N_FRAMES = 3

# Per-frame feature vector length.
#   126 = 2 hands x 21 landmarks x 3 coords          (handshape)
#   + 6 = 2 wrists x 3 coords vs shoulder midpoint   (location, when enabled)
# Must match lgja_features.TOTAL_FEATURES.
FRAME_FEATURES = 132 if USE_BODY_ANCHOR else 126

# How a resampled (SEQUENCE_LENGTH, FRAME_FEATURES) motion becomes the model
# input vector:
#   "raw"        -> flatten all frames (SEQUENCE_LENGTH * FRAME_FEATURES). Robust
#                   to imperfect live segmentation; this is the proven baseline.
#   "trajectory" -> start/end/velocity/path summary (4 * FRAME_FEATURES). Lower
#                   dimensional, but fragile at live sign boundaries. Phase B.
#   "both"       -> concatenate the two.
# Compared on the 211-clip dataset with identical 5-fold CV (random_state=42):
#   raw        1890 feats -> 93.8% (+/- 4.9%)   folds 98/98/90/98/86
#   trajectory  504 feats -> 95.2% (+/- 2.6%)
#   both       2394 feats -> 96.2% (+/- 1.9%)   <- selected
# "both" wins mainly on stability (fold spread more than halved), at +9 ms per
# prediction (36.6 vs 27.2 ms) - the model runs every 4th frame, so no real-time
# cost. NOTE: mode was selected on the same CV used to report it, so quote 96.2%
# as "best of three feature designs compared by cross-validation".
FEATURE_MODE = "both"

# How the live path turns a stream of frames into a recognised sign.
#
#   "sliding"  - classify the last SEQUENCE_LENGTH consecutive frames, every
#                few frames, and majority-vote. Reacts during the sign, but
#                shows the model only the most recent ~0.5 s, while the trainer
#                saw the WHOLE motion resampled. That mismatch is why signs
#                whose distinctive part is early (Te lutem: hands coming
#                together) get read as whatever their final pose resembles.
#
#   "segment"  - accumulate frames while the hand is up and classify ONCE when
#                it goes down, over the whole motion. Identical to how the
#                model was trained. One prediction per sign, no mid-sign
#                flicker, but the word appears after the sign, not during.
#
# Measured on a HELD-OUT signer (train signer 1, replay signer 2's videos
# through each loop): sliding 27.2%, segment 42.9% - a 58% relative gain,
# winning or tying on every sign but one.
#   PS>  $env:LGJA_MODE = "sliding"    to compare
INFERENCE_MODE = os.environ.get("LGJA_MODE", "segment").lower()

# Frames of no hand before a segment is considered finished (segment mode).
SEGMENT_END_GAP_FRAMES = int(os.environ.get("LGJA_SEG_GAP", "3"))

# Real-time inference behaviour (sliding-window continuous prediction)
PREDICT_EVERY_N_FRAMES = 4          # run the model every N frames, not every frame
CONFIDENCE_THRESHOLD = 0.50         # below this -> "not sure", ignore
SMOOTHING_WINDOW = 5                # majority vote over the last N predictions
MIN_FRAMES_PER_GESTURE = 6          # ignore blips shorter than this
WORD_COOLDOWN_FRAMES = 15           # don't add the same word twice within this many frames

# Label used for "no sign / resting / random movement".
BACKGROUND_LABEL = "Background"
