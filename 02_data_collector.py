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
import datetime
import glob
import json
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

# Vocabulary, numbered as in AlbSLTVocabulry.docx. Keys 1-9 are unchanged from
# the original nine signs (the 163 clips already recorded use them), 0 and the
# letters cover 10-31, and 'b' stays Background.
# Reserved and therefore never a label: SPACE (record), 'z' (undo), ESC (exit).
GESTURE_LABELS = {
    # 1-9: the original nine - DO NOT REASSIGN, existing clips depend on them
    '1': 'Pershendetje', '2': 'Quhem', '3': 'Faleminderit', '4': 'Eja',
    '5': 'Me fal', '6': 'Shqiperi', '7': 'Qaj', '8': 'Mirupafshim', '9': 'Te dua',

    # 10-13: politeness, state, pronouns
    '0': 'Te lutem',        # 10
    'l': 'I lodhur',        # 11  L-odhur
    'u': 'Une',             # 12  U-ne
    't': 'Ti',              # 13  T-i

    # 14-19: health and emergency
    'n': 'Ndihme',          # 14  N-dihme
    's': 'I semure',        # 15  S-emure
    'i': 'Ilac',            # 16  I-lac
    'p': 'Spital',          # 17  s-P-ital
    'a': 'Ambulance',       # 18  A-mbulance
    'c': 'Polici',          # 19  poli-C-i

    # 20-21: actions on objects
    'h': 'Hap deren',       # 20  H-ap
    'm': 'Mbyll',           # 21  M-byll

    # 22-26: question words
    'k': 'Kush',            # 22  K-ush
    'w': 'Ku',              # 23  (k and r taken by Kush/Kur)
    'r': 'Kur',             # 24  ku-R
    'g': 'Shkoj',           # 25  Shkoj / Iki
    'f': 'Cfare',           # 26  C-F-are

    # 27-31: remaining
    'e': 'Hape',            # 27  hap-E
    'j': 'Kam uri',         # 28
    'q': 'Buzeqeshje',      # 29  buze-Q-eshje
    'd': 'Jam dakort',      # 30  D-akort
    'x': 'Shqetesim',       # 31
    'o': 'Ne rregull',      # 32  O-K

    'b': config.BACKGROUND_LABEL,   # 33: non-sign / resting / random movement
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


def _session_id():
    """config.SESSION_ID, or today's date when it was left blank."""
    return config.SESSION_ID or datetime.date.today().isoformat()


def save_raw_video(frames, timestamps, path):
    """
    Write the untouched camera frames of one recording to disk.

    WHY: the .npy beside it holds only the extracted per-frame vector, so any
    later change to the feature definition invalidates the whole dataset. Keep
    the video and the features can be re-extracted offline instead of
    re-filming. Returns the written path, or None if the codec was unavailable.

    Frames must be the CLEAN camera image - captured before the landmark
    overlay and HUD are drawn - otherwise the drawings are baked in and the
    video is useless for re-extraction.
    """
    if not frames:
        return None

    # Real capture rate, so a re-extraction knows the true timing.
    fps = 30.0
    if len(timestamps) > 1:
        elapsed = timestamps[-1] - timestamps[0]
        if elapsed > 0:
            fps = max(1.0, min(60.0, (len(timestamps) - 1) / elapsed))

    h, w = frames[0].shape[:2]
    for fourcc_name, suffix in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        out_path = os.path.splitext(path)[0] + suffix
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc_name),
                                 fps, (w, h))
        if writer.isOpened():
            for f in frames:
                writer.write(f)
            writer.release()
            meta = {
                "video": os.path.basename(out_path),
                "frames": len(frames),
                "fps": round(fps, 2),
                "width": w,
                "height": h,
                "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
                "signer": config.SIGNER_ID,
                "session": _session_id(),
                "use_body_anchor": config.USE_BODY_ANCHOR,
                "frame_features": TOTAL_FEATURES,
                "sequence_length": SEQUENCE_LENGTH,
            }
            with open(os.path.splitext(out_path)[0] + ".json", "w",
                      encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
            return out_path
        writer.release()
    return None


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
    print("Social    : [1]Pershendetje [2]Quhem [3]Faleminderit [4]Eja [5]Me fal")
    print("            [6]Shqiperi [7]Qaj [8]Mirupafshim [9]Te dua [0]Te lutem")
    print("Person    : [u]Une [t]Ti [l]I lodhur [j]Kam uri [q]Buzeqeshje")
    print("Health    : [n]Ndihme [s]I semure [i]Ilac [p]Spital [a]Ambulance [c]Polici")
    print("Actions   : [h]Hap deren [m]Mbyll [e]Hape [g]Shkoj [x]Shqetesim [d]Jam dakort")
    print("            [o]Ne rregull")
    print("Questions : [k]Kush [w]Ku [r]Kur [f]Cfare")
    print("Other     : [b]Background   [z]undo last save   [ESC]exit")
    print("\nCurrent counts on disk:")
    for lbl in sorted(set(GESTURE_LABELS.values())):
        print(f"  {lbl:<16} {counts.get(lbl, 0):>3}")
    print()

    if config.SAVE_RAW_VIDEO:
        os.makedirs(config.RAW_VIDEO_DIR, exist_ok=True)
        print(f"Raw video ON  -> {os.path.relpath(config.RAW_VIDEO_DIR, config.PROJECT_ROOT)}"
              f"  (set $env:LGJA_RAW = 0 to disable)")

    print(f"Signer: {config.SIGNER_ID}    Session: {_session_id()}"
          f"    (set $env:LGJA_SIGNER / $env:LGJA_SESSION to change)")

    recording = False
    countdown_until = None   # timestamp recording starts, or None
    current_frames = []
    raw_frames = []
    raw_times = []
    session_saved = []  # (label, npy_path, video_path) saved this session, for undo
    last_msg = "SPACE to start recording a sign"

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        # Copy BEFORE the landmark overlay and HUD are drawn onto `frame`,
        # so the saved video is the raw camera image.
        clean_frame = frame.copy()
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

        if key == 32:  # SPACE: arm countdown / start / stop
            if countdown_until is not None:
                # SPACE during the countdown cancels it.
                countdown_until = None
                last_msg = "Countdown cancelled. SPACE to try again."
            elif recording:
                recording = False
                last_msg = (f"STOPPED - {len(current_frames)} frames. "
                            f"Press a label key to save, or SPACE to discard.")
            elif config.COUNTDOWN_SECONDS > 0:
                countdown_until = time.time() + config.COUNTDOWN_SECONDS
                last_msg = "Get into position..."
            else:
                recording = True
                current_frames = []
                raw_frames = []
                raw_times = []
                last_msg = "RECORDING - perform the sign now..."

        # Countdown expiry starts the recording. Buffers are cleared HERE, not
        # when SPACE was pressed, so nothing captured while getting into
        # position ends up in the clip.
        if countdown_until is not None and time.time() >= countdown_until:
            countdown_until = None
            recording = True
            current_frames = []
            raw_frames = []
            raw_times = []
            pose_tracker.reset()
            last_msg = "RECORDING - perform the sign now..."

        if recording:
            # Call unconditionally: extract_frame_features() already zero-pads
            # the hand block when no hand is visible, and this way the body
            # anchor is still recorded for those frames instead of being
            # thrown away with it.
            feats = extract_frame_features(results.multi_hand_landmarks,
                                           results.multi_handedness,
                                           pose_landmarks)
            current_frames.append(feats)
            if config.SAVE_RAW_VIDEO and len(raw_frames) < config.MAX_RAW_FRAMES:
                raw_frames.append(clean_frame)
                raw_times.append(time.time())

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
                    csv.writer(f).writerow([rel, label, config.SIGNER_ID,
                                            _session_id()])
                counts[label] += 1

                vpath = None
                if config.SAVE_RAW_VIDEO:
                    vpath = save_raw_video(
                        raw_frames, raw_times,
                        os.path.join(config.RAW_VIDEO_DIR, f"{label}_{next_index[label]:04d}"))
                    if vpath is None:
                        last_vid = "  [!] video not saved - no codec"
                    else:
                        last_vid = f"  +{os.path.basename(vpath)}"
                else:
                    last_vid = ""

                session_saved.append((label, fpath, vpath))
                last_msg = (f"Saved {fname}  ({len(current_frames)} raw -> "
                            f"{SEQUENCE_LENGTH})   {label}: {counts[label]}/{TARGET_PER_CLASS}"
                            f"{last_vid}")
            current_frames = []
            raw_frames = []
            raw_times = []

        # Undo
        if key_char == 'z' and session_saved:
            label, fpath, vpath = session_saved.pop()
            if os.path.exists(fpath):
                os.remove(fpath)
            # Also drop its row from the index. Without this the row survives,
            # the per-label counter steps back, and the NEXT recording of this
            # label writes the same filename again - leaving two index rows
            # pointing at one file. The trainer then loads that clip twice,
            # which leaks a near-duplicate across the train/test split.
            rel_gone = os.path.relpath(fpath, config.PROJECT_ROOT).replace("\\", "/")
            if os.path.exists(config.INDEX_FILE):
                with open(config.INDEX_FILE, newline="", encoding="utf-8") as f:
                    kept = [row for row in csv.reader(f) if not (row and row[0] == rel_gone)]
                with open(config.INDEX_FILE, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(kept)
            if vpath:
                for extra in (vpath, os.path.splitext(vpath)[0] + ".json"):
                    if os.path.exists(extra):
                        os.remove(extra)
            counts[label] = max(0, counts[label] - 1)
            next_index[label] = max(0, next_index[label] - 1)
            last_msg = f"Deleted last sample of '{label}'. Now {counts[label]}."
            print(f"  (undo) removed {os.path.basename(fpath)} - "
                  f"remember to run rebuild_index.py before training")

        # Countdown overlay: large digit in the middle of the frame, so it is
        # readable from arm's length while getting into position.
        if countdown_until is not None:
            remaining = max(0.0, countdown_until - time.time())
            digit = str(int(remaining) + 1)
            size, _ = cv2.getTextSize(digit, cv2.FONT_HERSHEY_SIMPLEX, 6.0, 12)
            org = ((config.FRAME_WIDTH - size[0]) // 2,
                   (config.FRAME_HEIGHT + size[1]) // 2)
            cv2.putText(frame, digit, org, cv2.FONT_HERSHEY_SIMPLEX, 6.0,
                        (0, 0, 0), 16, cv2.LINE_AA)
            cv2.putText(frame, digit, org, cv2.FONT_HERSHEY_SIMPLEX, 6.0,
                        (0, 200, 255), 6, cv2.LINE_AA)

        # HUD
        cv2.rectangle(frame, (0, 0), (config.FRAME_WIDTH, 60), (20, 20, 20), -1)
        color = ((0, 165, 255) if countdown_until is not None
                 else (0, 0, 255) if recording else (0, 255, 0))
        cv2.putText(frame, last_msg[:70], (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        state = (f"starting in {max(0.0, countdown_until - time.time()):.1f}s"
                 if countdown_until is not None
                 else f"REC {len(current_frames)}" if recording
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
