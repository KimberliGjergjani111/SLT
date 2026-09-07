"""
Real-time LGJA translator (OpenCV window version).

This is the reliable fallback for your defense - no browser, no web server, just
a window. app.py is the same logic wrapped in a website.

HOW IT RECOGNISES (sliding-window continuous, the proven approach):
  While your hand is visible, the last SEQUENCE_LENGTH frames are kept in a
  buffer and the model is run every few frames. Predictions are majority-voted
  over a short window; a stable, confident, non-Background prediction is
  appended to the sentence (with a cooldown so one sign isn't added twice).
  When your hand leaves the frame the buffer resets - that is the word break.

TIPS FOR IT TO WORK
  * Sit back far enough that your head AND hands fit in the frame.
  * Avoid a bright window directly behind you - backlight makes MediaPipe lose
    the hand (watch the "HAND" indicator: it must say YES while you sign).
  * Sign at a steady pace, pause briefly between signs.

Keys:  c = clear sentence   BACKSPACE = delete last word   q / ESC = quit
"""

import math
import time
from collections import Counter, deque

import cv2
import numpy as np
import pickle
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_pose import PoseTracker
from lgja_recognizer import SignRecognizer
from lgja_sequence_features import sequence_to_features, FEATURE_VECTOR_LENGTH
from gloss_to_sentence import translate_glosses_to_sentence

VOTE_MIN = max(2, math.ceil(config.SMOOTHING_WINDOW * 0.6))

# OpenCV's built-in font is ASCII only (renders 'ë' as '??'). Strip diacritics
# for the window HUD; the Streamlit app shows proper Albanian.
_ASCII = str.maketrans("ëËçÇ", "eEcC")


def ascii_safe(text):
    return text.translate(_ASCII)


def load_model():
    with open(config.MODEL_FILE, "rb") as f:
        return pickle.load(f)



def check_model_matches_features(model):
    """
    The .pkl stores a model of a fixed input width. If config.USE_BODY_ANCHOR
    was flipped since training, that width no longer matches what the live
    pipeline builds, and sklearn would raise a confusing shape error deep
    inside the capture loop. Fail immediately with an actionable message.
    """
    expected = FEATURE_VECTOR_LENGTH
    actual = getattr(model, "n_features_in_", None)
    if actual is not None and actual != expected:
        lines = [
            "",
            f"Model / feature mismatch: lgja_model.pkl expects {actual} inputs, "
            f"but the current settings build {expected}.",
            f"config.USE_BODY_ANCHOR is {config.USE_BODY_ANCHOR}; the model was "
            f"trained under the other setting.",
            "",
            "Retrain on data recorded with the current setting:",
            "    python rebuild_index.py",
            "    python 03_model_trainer.py",
            "or flip config.USE_BODY_ANCHOR back to use the existing model.",
            "",
        ]
        raise SystemExit(chr(10).join(lines))

def main():
    model = load_model()
    check_model_matches_features(model)
    print("Model loaded. Classes:", list(model.classes_))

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
        print(f"ERROR: cannot open camera {config.CAMERA_INDEX}. "
              f"Set $env:LGJA_CAMERA to 0 or 1.")
        return

    recognizer = SignRecognizer(model)
    print(f"Inference mode: {recognizer.mode}"
          f"   (set $env:LGJA_MODE to 'sliding' or 'segment')")
    glosses = []

    top_label, top_conf = "-", 0.0
    stable_label = "-"
    fps, fps_t = 0.0, time.time()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        pose_landmarks = pose_tracker.get(rgb)
        has_hand = bool(results.multi_hand_landmarks)

        if has_hand:
            for lm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        # ---- inference (mode chosen by config.INFERENCE_MODE) ---- #
        features = extract_frame_features(results.multi_hand_landmarks,
                                          results.multi_handedness,
                                          pose_landmarks)
        top_label, top_conf, emitted = recognizer.update(has_hand, features)
        if emitted:
            glosses.append(emitted)
        stable_label = emitted or (glosses[-1] if glosses else "-")

        # ---- HUD ---- #
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-6)
        fps_t = now

        cv2.rectangle(frame, (0, 0), (config.FRAME_WIDTH, 108), (15, 15, 15), -1)
        pending = len(recognizer._acc) if recognizer.mode == "segment" else len(recognizer._buffer)
        hud = (f"HAND: {'YES' if has_hand else 'NO ':<3}  [{recognizer.mode}] "
               f"frames {pending:2d}  {fps:4.1f}fps")
        cv2.putText(frame, hud, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0) if has_hand else (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"guess: {top_label} {top_conf*100:3.0f}%   stable: {stable_label}",
                    (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        sentence = ascii_safe(translate_glosses_to_sentence(glosses)) or "[standing by]"
        cv2.putText(frame, sentence[:58], (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "c=clear  backspace=undo  q=quit", (12, 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

        cv2.imshow("LGJA Real-Time Translator", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('c'):
            glosses, last_added = [], None
        if key == 8 and glosses:
            glosses.pop()
            last_added = glosses[-1] if glosses else None

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Final sentence:", translate_glosses_to_sentence(glosses))


if __name__ == "__main__":
    main()
