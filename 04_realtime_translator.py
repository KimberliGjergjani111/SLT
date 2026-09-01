"""
Real-time LGJA translator (OpenCV window version).

This is the reliable fallback for your defense - no browser, no web server, just
a window. app.py is the same logic wrapped in a website.

SEGMENTATION (matches how the data was collected):
  raise hand -> sign -> lower / remove hand
The moment your hand leaves the frame for a few frames, the accumulated motion
is classified as ONE sign and appended to the sentence. Sign isolated signs
with a short pause between them.

Keys:  c = clear sentence   BACKSPACE = delete last word   q / ESC = quit
"""

import time
from collections import deque

import cv2
import numpy as np
import pickle
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_sequence_features import sequence_to_features
from gloss_to_sentence import translate_glosses_to_sentence

HAND_ABSENT_FRAMES_TO_FINALIZE = 5


def load_model():
    with open(config.MODEL_FILE, "rb") as f:
        return pickle.load(f)


def main():
    model = load_model()
    print("Model loaded. Classes:", list(model.classes_))

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    cam_arg = (config.CAMERA_INDEX, cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (config.CAMERA_INDEX,)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {config.CAMERA_INDEX}. "
              f"Set $env:LGJA_CAMERA to 0 or 1.")
        return

    motion_frames = []
    absent_count = 0
    glosses = []
    last_sign = "-"
    last_conf = 0.0
    fps_t, fps = time.time(), 0.0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        has_hand = bool(results.multi_hand_landmarks)

        if has_hand:
            absent_count = 0
            for lm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
            motion_frames.append(
                extract_frame_features(results.multi_hand_landmarks, results.multi_handedness)
            )
        else:
            absent_count += 1
            if motion_frames and absent_count >= HAND_ABSENT_FRAMES_TO_FINALIZE:
                if len(motion_frames) >= config.MIN_FRAMES_PER_GESTURE:
                    feats = sequence_to_features(motion_frames).reshape(1, -1)
                    proba = model.predict_proba(feats)[0]
                    i = int(np.argmax(proba))
                    label, conf = model.classes_[i], float(proba[i])
                    last_sign, last_conf = label, conf
                    if conf >= config.CONFIDENCE_THRESHOLD and label != config.BACKGROUND_LABEL:
                        if not glosses or glosses[-1] != label:
                            glosses.append(label)
                motion_frames = []

        # ---- HUD ---- #
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6))
        fps_t = now

        cv2.rectangle(frame, (0, 0), (config.FRAME_WIDTH, 100), (15, 15, 15), -1)
        rec = f"capturing {len(motion_frames)}" if motion_frames else "waiting for hand"
        cv2.putText(frame, f"{rec}   {fps:4.1f} fps", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"last sign: {last_sign} ({last_conf*100:.0f}%)", (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        sentence = translate_glosses_to_sentence(glosses) or "[standing by]"
        cv2.putText(frame, sentence[:60], (12, 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("LGJA Real-Time Translator", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('c'):
            glosses, motion_frames = [], []
        if key == 8 and glosses:  # BACKSPACE
            glosses.pop()

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Final sentence:", translate_glosses_to_sentence(glosses))


if __name__ == "__main__":
    main()
