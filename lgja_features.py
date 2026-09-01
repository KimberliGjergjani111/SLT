"""
Shared feature-extraction logic for the LGJA translator.

WHY THIS FILE EXISTS:
The original codebase had the landmark-extraction logic (wrist-subtraction,
padding to 126 features) copy-pasted independently in 02_data_collector.py,
04_realtime_translator.py, and app.py. That's a real risk: if you improve
normalization in one file (as we did here, adding scale invariance and
handedness-consistent ordering) and forget to update the other two, your
model will be trained on one feature definition and evaluated/deployed on
another, silently. Import from this module everywhere instead.
"""

import numpy as np

TOTAL_FEATURES = 126  # 2 hands x 21 joints x 3 coords


def extract_normalized_landmarks(hand_landmarks):
    """
    Translation-invariant (wrist-relative) AND scale-invariant (divided by
    wrist-to-middle-fingertip distance) feature extraction for one hand.
    Scale invariance matters because otherwise the same sign performed
    closer to or farther from the camera produces different feature values.
    """
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = coords[0]
    relative = coords - wrist

    middle_fingertip = coords[12]
    scale = np.linalg.norm(middle_fingertip - wrist)
    if scale < 1e-6:
        scale = 1e-6
    normalized = relative / scale

    return normalized.flatten().tolist()


def order_hands_by_handedness(multi_hand_landmarks, multi_handedness):
    """
    Ensures a consistent Left/Right ordering of detected hands across frames,
    so the same 63-value block always represents the same physical hand.
    Without this, two-handed signs can have their feature halves scrambled
    between recording sessions (MediaPipe does not guarantee detection order).
    """
    paired = list(zip(multi_hand_landmarks, multi_handedness))
    paired.sort(key=lambda p: p[1].classification[0].label)
    return [lm for lm, _ in paired]


def extract_frame_features(multi_hand_landmarks, multi_handedness):
    """Full pipeline: order hands, extract+normalize each, pad/truncate to 126."""
    features = []
    if multi_hand_landmarks:
        ordered_hands = order_hands_by_handedness(multi_hand_landmarks, multi_handedness)
        for hand_landmarks in ordered_hands:
            features.extend(extract_normalized_landmarks(hand_landmarks))

    while len(features) < TOTAL_FEATURES:
        features.append(0.0)
    return features[:TOTAL_FEATURES]