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

FEATURE LAYOUT
  [0:126]   hand shape  - 2 hands x 21 joints x 3 coords, wrist-relative and
                          scale-normalised. Describes the HANDSHAPE only.
  [126:132] body anchor - each wrist's position relative to the shoulder
                          midpoint, divided by shoulder width. Present only
                          when config.USE_BODY_ANCHOR is True.

WHY THE BODY ANCHOR EXISTS:
The hand block subtracts the wrist from every joint, so the wrist itself is
pinned to (0,0,0) in every frame. That discards TWO things: where on the body
the sign is made, and whether the hand travels through space at all. Signs
that share a handshape but differ in location (Pershendetje vs Me fal vs
Mirupafshim, which account for 6 of the 8 cross-validation errors in the
hands-only model) are therefore indistinguishable in principle, not just in
practice. The body anchor restores both, in 6 numbers, while staying
translation- and scale-invariant: dividing by shoulder width keeps a signer
who is closer to the camera, or simply larger, mapped to the same values.
"""

import numpy as np

import config

HAND_FEATURES = 126   # 2 hands x 21 joints x 3 coords
BODY_FEATURES = 6     # 2 wrists x 3 coords, relative to the shoulder midpoint

USE_BODY_ANCHOR = getattr(config, "USE_BODY_ANCHOR", False)
TOTAL_FEATURES = HAND_FEATURES + (BODY_FEATURES if USE_BODY_ANCHOR else 0)

# MediaPipe Pose landmark indices (see mp.solutions.pose.PoseLandmark).
_L_SHOULDER, _R_SHOULDER = 11, 12
_L_WRIST, _R_WRIST = 15, 16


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


def extract_body_anchor(pose_landmarks):
    """
    WHERE the hands are, in 6 numbers: each wrist relative to the shoulder
    midpoint, divided by shoulder width.

    Both wrists and both shoulders are read from the SAME Pose result, so all
    six values share one coordinate frame. (The wrist z from MediaPipe Hands
    could not be used here: hand landmarks are expressed relative to their own
    wrist, so that z is identically zero.)

    Ordering is Left wrist then Right wrist, matching the alphabetical
    Left/Right ordering that order_hands_by_handedness() imposes on the hand
    block, so both halves of the vector always describe the same physical hand.

    Returns BODY_FEATURES zeros when no body is detected - the same convention
    the hand block uses for a missing hand.
    """
    if pose_landmarks is None:
        return [0.0] * BODY_FEATURES

    lm = pose_landmarks.landmark
    left_shoulder = np.array([lm[_L_SHOULDER].x, lm[_L_SHOULDER].y, lm[_L_SHOULDER].z])
    right_shoulder = np.array([lm[_R_SHOULDER].x, lm[_R_SHOULDER].y, lm[_R_SHOULDER].z])

    midpoint = (left_shoulder + right_shoulder) / 2.0
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
    if shoulder_width < 1e-6:
        shoulder_width = 1e-6

    values = []
    for idx in (_L_WRIST, _R_WRIST):
        wrist = np.array([lm[idx].x, lm[idx].y, lm[idx].z])
        values.extend(((wrist - midpoint) / shoulder_width).tolist())
    return values


def extract_frame_features(multi_hand_landmarks, multi_handedness,
                           pose_landmarks=None):
    """
    Full pipeline: order hands, extract+normalize each, pad/truncate to
    HAND_FEATURES, then append the body anchor when it is enabled.

    pose_landmarks is optional so that the hands-only schema keeps working
    unchanged (config.USE_BODY_ANCHOR = False).
    """
    features = []
    if multi_hand_landmarks:
        ordered_hands = order_hands_by_handedness(multi_hand_landmarks, multi_handedness)
        for hand_landmarks in ordered_hands:
            features.extend(extract_normalized_landmarks(hand_landmarks))

    while len(features) < HAND_FEATURES:
        features.append(0.0)
    features = features[:HAND_FEATURES]

    if USE_BODY_ANCHOR:
        features.extend(extract_body_anchor(pose_landmarks))

    return features[:TOTAL_FEATURES]
