"""
Records whole SIGN MOTIONS (not single frames) for training the sequence model.

WORKFLOW
  1. Press SPACE  -> start recording
  2. Perform the full sign
  3. Press SPACE  -> stop recording
  4. Press the sign's label key -> saves the motion as one training example
     (press SPACE again instead to discard and retry)

KEY FIXES vs the old version
  * The per-label counter now RESUMES from what is already on disk, so a new
    session can never overwrite Pershendetje_0001.npy again.
  * Camera / sequence length / paths all come from config.py.
  * On-screen counter shows progress toward the target samples per class.
  * Press 'z' to undo (delete) the last sample you saved this session.
"""

import csv
import glob
import os
import re
import time
from collections import Counter

import cv2
import numpy as np
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features, TOTAL_FEATURES
from lgja_pose import PoseTracker
from lgja_sequence_features import pad_or_truncate_sequence

SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
TARGET_PER_CLASS = 40  # collection goal, shown on screen only

GESTURE_LABELS = {
    '1': 'Pershendetje', '2': 'Quhem', '3': 'Faleminderit', '4': 'Eja',
    '5': 'Me fal', '6': 'Shqiperi', '7': 'Qaj', '8': 'Mirupafshim', '9': 'Te dua',
    'b': config.BACKGROUND_LABEL,   # non-sign / resting / random movement
    'q': 'Jug', 'w': 'Veri', 'e': 'I mesem', 'r': 'Hap', 't': 'Mbyll',
    'a': 'I semure', 's': 'Ilac', 'd': 'Ndihme', 'f': 'Polici', 'g': 'Ambulance',
    'h': 'Spital',
}

FILENAME_RE = re.compile(r"^(?P<label>.+)_(?P<num>\d+)\.npy$")


def scan_existing_counts():
    """Return {label: (count, max_index)} from files already on disk."""
    counts, max_idx = Counter(), {}
    for path in glob.glob(os.path.join(config.DATA_DIR, "*.npy")):
        m = FILENAME_RE.match(os.path.basename(path))
        if not m:
            continue
        label, num = m.group("label"), int(m.group("num"))
        counts[label] += 1
        max_idx[label] = max(max_idx.get(label, 0), num)
    return counts, max_idx


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    if not os.path.exists(config.INDEX_FILE):
        with open(config.INDEX_FILE, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["filepath", "label"])

    counts, next_index = scan_existing_counts()
    # next_index[label] is the highest number used so far; new files start above it
    for lbl in GESTURE_LABELS.values():
        next_index.setdefault(lbl, 0)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    pose_tracker = PoseTracker()

    cam_arg = (config.CAMERA_INDEX, cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (config.CAMERA_INDEX,)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: could not open camera index {config.CAMERA_INDEX}. "
              f"Set $env:LGJA_CAMERA to 0 or 1 and retry.")
        return

    print("\n================ LGJA SEQUENCE COLLECTOR ================")
    print(f"Resampling every recording to {SEQUENCE_LENGTH} frames. Target: {TARGET_PER_CLASS}/class.")
    print("Social:     [1]Pershendetje [2]Quhem [3]Faleminderit [4]Eja [5]Me fal "
          "[6]Shqiperi [7]Qaj [8]Mirupafshim [9]Te dua")
    print("Navigation: [q]Jug [w]Veri [e]I mesem [r]Hap [t]Mbyll")
    print("Health:     [a]I semure [s]Ilac [d]Ndihme [f]Polici [g]Ambulance [h]Spital")
    print("Other:      [b]Background   [z]undo last save   [ESC]exit")
    print("\nCurrent counts on disk:")
    for lbl in sorted(set(GESTURE_LABELS.values())):
        print(f"  {lbl:<16} {counts.get(lbl, 0):>3}")
    print()

    recording = False
    current_frames = []
    session_saved = []  # (label, filepath) saved this session, for undo
    last_msg = "SPACE to start recording a sign"

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        pose_landmarks = pose_tracker.get(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        key = cv2.waitKey(1) & 0xFF
        key_char = chr(key).lower() if 0 < key < 256 else ''

        if key == 32:  # SPACE toggles recording
            recording = not recording
            if recording:
                current_frames = []
                last_msg = "RECORDING - perform the sign now..."
            else:
                last_msg = (f"STOPPED - {len(current_frames)} frames. "
                            f"Press a label key to save, or SPACE to discard.")

        if recording:
            if results.multi_hand_landmarks:
                feats = extract_frame_features(results.multi_hand_landmarks,
                                               results.multi_handedness,
                                               pose_landmarks)
            else:
                feats = [0.0] * TOTAL_FEATURES
            current_frames.append(feats)

        # Save
        if key_char in GESTURE_LABELS and current_frames and not recording:
            label = GESTURE_LABELS[key_char]
            if len(current_frames) < config.MIN_FRAMES_PER_GESTURE:
                last_msg = (f"Too short ({len(current_frames)} frames) - not saved. "
                            f"Sign a bit slower.")
            else:
                seq = pad_or_truncate_sequence(current_frames, SEQUENCE_LENGTH)
                next_index[label] += 1
                fname = f"{label}_{next_index[label]:04d}.npy"
                fpath = os.path.join(config.DATA_DIR, fname)
                np.save(fpath, seq)
                rel = os.path.relpath(fpath, config.PROJECT_ROOT).replace("\\", "/")
                with open(config.INDEX_FILE, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([rel, label])
                counts[label] += 1
                session_saved.append((label, fpath))
                last_msg = (f"Saved {fname}  ({len(current_frames)} raw -> "
                            f"{SEQUENCE_LENGTH})   {label}: {counts[label]}/{TARGET_PER_CLASS}")
            current_frames = []

        # Undo
        if key_char == 'z' and session_saved:
            label, fpath = session_saved.pop()
            if os.path.exists(fpath):
                os.remove(fpath)
            counts[label] = max(0, counts[label] - 1)
            next_index[label] = max(0, next_index[label] - 1)
            last_msg = f"Deleted last sample of '{label}'. Now {counts[label]}."
            print(f"  (undo) removed {os.path.basename(fpath)} - "
                  f"remember to run rebuild_index.py before training")

        # HUD
        cv2.rectangle(frame, (0, 0), (config.FRAME_WIDTH, 60), (20, 20, 20), -1)
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(frame, last_msg[:70], (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        state = (f"REC {len(current_frames)}" if recording
                 else f"{len(current_frames)} frames ready" if current_frames
                 else "idle")
        cv2.putText(frame, state, (10, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        cv2.imshow("LGJA Sequence Collector", frame)

        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("\nSession saved:", Counter(l for l, _ in session_saved))
    print("Run:  python rebuild_index.py   then   python 03_model_trainer.py")


if __name__ == "__main__":
    main()
