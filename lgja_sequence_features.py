"""
Turns a variable-length recorded hand motion into a FIXED-SIZE feature vector
that captures both hand shape and movement, so a lightweight classifier
(RandomForest) can learn dynamic signs.

WHY THIS DESIGN (for your defense):
A neural sequence model (LSTM/GRU) is the "textbook" way to model this, and we
add one in Phase B for comparison. But a classical classifier on engineered
motion features trains in seconds on a laptop, never silently overfits 20
samples/class the way a small LSTM can, and is trivial to explain. It is the
same "reduce the problem to features a small model can handle" logic that
justified using MediaPipe landmarks instead of raw pixels in the first place.

IMPORTANT: every inference path (04_realtime_translator.py and app.py) and the
trainer (03_model_trainer.py) must build the model input the SAME way. They all
call sequence_to_features() below - do not reimplement it anywhere else.
"""

import numpy as np

import config

SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
FRAME_FEATURES = config.FRAME_FEATURES  # 126, from lgja_features.TOTAL_FEATURES
FEATURE_MODE = config.FEATURE_MODE

_LENGTHS = {
    "raw": SEQUENCE_LENGTH * FRAME_FEATURES,
    "trajectory": 4 * FRAME_FEATURES,
    "both": SEQUENCE_LENGTH * FRAME_FEATURES + 4 * FRAME_FEATURES,
}
FEATURE_VECTOR_LENGTH = _LENGTHS[FEATURE_MODE]


def pad_or_truncate_sequence(frames, target_len=SEQUENCE_LENGTH):
    """
    frames: list of FRAME_FEATURES-length vectors captured during one gesture.
    Returns a (target_len, FRAME_FEATURES) float32 array so every example -
    whether the user signed fast or slow - ends up the same shape.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if len(frames) == 0:
        return np.zeros((target_len, FRAME_FEATURES), dtype=np.float32)
    if frames.ndim == 1:
        frames = frames.reshape(1, -1)

    # Guard against a feature-schema mismatch. .npy clips store the per-frame
    # vector, not raw video, so a dataset recorded with config.USE_BODY_ANCHOR
    # set differently cannot be reused. Without this check the trainer would
    # happily fit a model of the wrong width and only fail (or worse, silently
    # misbehave) at inference time.
    if frames.shape[1] != FRAME_FEATURES:
        raise ValueError(
            f"Feature schema mismatch: got {frames.shape[1]} values per frame, "
            f"expected {FRAME_FEATURES} (config.USE_BODY_ANCHOR="
            f"{getattr(config, 'USE_BODY_ANCHOR', False)}). "
            f"These clips were recorded under the other setting. Either flip "
            f"config.USE_BODY_ANCHOR back, or re-record the dataset with "
            f"02_data_collector.py."
        )

    if len(frames) >= target_len:
        # Uniform resampling across the WHOLE recorded motion, so a slow sign
        # and a fast sign both describe their full start-to-end arc.
        idx = np.linspace(0, len(frames) - 1, target_len).astype(int)
        return frames[idx]

    # Recording shorter than target_len: repeat the final frame, so the padded
    # tail reads as ~zero velocity instead of inventing motion.
    pad = np.repeat(frames[-1:], target_len - len(frames), axis=0)
    return np.vstack([frames, pad])


def extract_trajectory_features(sequence):
    """
    sequence: (T, FRAME_FEATURES) array.

    For each landmark coordinate, computes:
      - start value    -> hand shape at the beginning of the motion
      - end value      -> hand shape at the end of the motion
      - mean |velocity| -> average frame-to-frame change (how fast it moved)
      - path length    -> total accumulated movement (how far it travelled)

    Captures BOTH static handshape (start/end) AND dynamic motion
    (velocity/path length, which a single-frame classifier cannot see).
    Output shape: (FEATURE_VECTOR_LENGTH,) = 4 * FRAME_FEATURES.
    """
    sequence = np.asarray(sequence, dtype=np.float32)
    start = sequence[0]
    end = sequence[-1]

    frame_diffs = np.diff(sequence, axis=0)                 # (T-1, F)
    if len(frame_diffs) == 0:
        mean_velocity = np.zeros_like(start)
        path_length = np.zeros_like(start)
    else:
        mean_velocity = np.mean(np.abs(frame_diffs), axis=0)
        path_length = np.sum(np.abs(frame_diffs), axis=0)

    return np.concatenate([start, end, mean_velocity, path_length]).astype(np.float32)


def sequence_to_features(raw_frames_or_sequence):
    """
    THE single entry point used by the trainer and every inference path.

    Accepts either a raw list of per-frame feature vectors (variable length,
    as collected live) or an already-resampled (SEQUENCE_LENGTH, FRAME_FEATURES)
    array (as loaded from a .npy file). Returns the FEATURE_VECTOR_LENGTH model
    input vector, per config.FEATURE_MODE.
    """
    seq = pad_or_truncate_sequence(raw_frames_or_sequence, SEQUENCE_LENGTH)
    flat = seq.flatten().astype(np.float32)
    if FEATURE_MODE == "raw":
        return flat
    traj = extract_trajectory_features(seq)
    if FEATURE_MODE == "trajectory":
        return traj
    return np.concatenate([flat, traj]).astype(np.float32)
