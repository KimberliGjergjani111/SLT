"""
Real-time LGJA translator (OpenCV window version) - SEGMENT-then-classify.

This is the reliable demo. app.py is the same logic wrapped in a website; both
share lgja_recognizer.py so they can't drift apart.

HOW IT WORKS
  While your hand is signing, frames are collected into a buffer (see
  lgja_recognizer.SignSegmenter). The sign is considered finished when EITHER
  your hand leaves the frame, OR it goes still for a moment (you can keep it up
  and just pause between signs). At that point ONE prediction is made on the
  whole motion - so the output does not flicker between labels the way
  continuous frame-by-frame prediction does.

  A finished motion is only accepted (added to the sentence) if the model is
  BOTH confident AND decisive - see lgja_recognizer.is_accepted(). Otherwise it
  is shown as "? rejected" and nothing is added. This is a partial fix for
  false positives on unknown signs; the real fix is recording more Background
  examples (see README, Phase B).

TIPS
  * Sit back so head + hands are both in frame; light in front of you, not behind.
  * Sign one word, pause (or lower the hand), then the next.

Keys:  c = clear sentence   BACKSPACE = delete last word   q / ESC = quit
"""

import time

import cv2
import pickle
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_recognizer import SignSegmenter, classify_motion, is_accepted
from gloss_to_sentence import translate_glosses_to_sentence

_ASCII = str.maketrans("ëËçÇ", "eEcC")
def ascii_safe(t): return t.translate(_ASCII)


def load_model():
    with open(config.MODEL_FILE, "rb") as f:
        return pickle.load(f)


def main():
    model = load_model()
    print("Model loaded. Classes:", list(model.classes_))

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    cam_arg = (config.CAMERA_INDEX, cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (config.CAMERA_INDEX,)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {config.CAMERA_INDEX}. Set $env:LGJA_CAMERA to 0 or 1.")
        return

    seg = SignSegmenter()
    frame_i = 0
    last_finalized_at = -10 ** 9

    glosses = []
    last_added = None
    result_txt = "-"
    result_color = (180, 180, 180)
    fps, fps_t = 0.0, time.time()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        has_hand = bool(results.multi_hand_landmarks)
        frame_i += 1

        feat = None
        if has_hand:
            for lm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
            feat = extract_frame_features(results.multi_hand_landmarks, results.multi_handedness)

        finished = seg.update(has_hand, feat)

        if finished and (frame_i - last_finalized_at) > config.FINALIZE_DEBOUNCE_FRAMES:
            out = classify_motion(model, seg.motion)
            last_finalized_at = frame_i
            if out is None:
                result_txt, result_color = "(too short)", (150, 150, 150)
            else:
                label, p1, margin = out
                if is_accepted(label, p1, margin):
                    result_txt = f"{label}  p={p1*100:.0f}%  m={margin*100:.0f}%"
                    result_color = (0, 220, 90)
                    if label != last_added:
                        glosses.append(label)
                        last_added = label
                else:
                    why = ("background" if label == config.BACKGROUND_LABEL
                           else f"unsure ({label} p={p1*100:.0f}% m={margin*100:.0f}%)")
                    result_txt, result_color = f"? rejected - {why}", (60, 140, 255)
            seg.reset()
        elif finished:
            seg.reset()

        # ---- HUD ---- #
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-6)
        fps_t = now

        if has_hand and seg.moved_enough:
            state = f"signing... {len(seg.motion)} frames"
        elif has_hand:
            state = "hand ready - start the sign"
        else:
            state = "no hand"

        cv2.rectangle(frame, (0, 0), (config.FRAME_WIDTH, 112), (15, 15, 15), -1)
        cv2.putText(frame, f"{state}   {fps:4.1f}fps", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (0, 255, 0) if has_hand else (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, ascii_safe(result_txt)[:58], (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, result_color, 2, cv2.LINE_AA)
        sentence = ascii_safe(translate_glosses_to_sentence(glosses)) or "[standing by]"
        cv2.putText(frame, sentence[:58], (12, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, "c=clear  backspace=undo  q=quit", (12, 106),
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
