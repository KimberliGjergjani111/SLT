"""
Streamlit website for the LGJA translator (local demo).

Runs the SAME sliding-window recognition logic as 04_realtime_translator.py, in
a browser page. The camera is opened on the machine running Streamlit, so use
this on your own laptop during the defense (`streamlit run app.py`). Real
browser-camera deployment is a Phase C upgrade (streamlit-webrtc).

Tips: sit back so head + hands both fit; avoid a bright window behind you; watch
the HAND indicator - it must be green while you sign.
"""

import math
import pickle
from collections import Counter, deque

import cv2
import numpy as np
import streamlit as st
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_pose import PoseTracker
from lgja_sequence_features import sequence_to_features, FEATURE_VECTOR_LENGTH
from gloss_to_sentence import glosses_to_sentence

VOTE_MIN = max(2, math.ceil(config.SMOOTHING_WINDOW * 0.6))

st.set_page_config(page_title="Albanian Sign Language Translator", layout="wide")
st.title("🇦🇱 Përkthyes i Gjuhës së Shenjave Shqipe (LGJA)")
st.caption("Sliding-window sign recognition. Sit back so your hands are in frame, "
           "sign at a steady pace, pause briefly between signs.")


@st.cache_resource
def load_model():
    with open(config.MODEL_FILE, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_hands():
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        model_complexity=config.HAND_MODEL_COMPLEXITY,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )


@st.cache_resource
def get_pose_tracker():
    return PoseTracker()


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


model = load_model()
check_model_matches_features(model)
hands = get_hands()
pose_tracker = get_pose_tracker()

ss = st.session_state
ss.setdefault("buffer", deque(maxlen=config.SEQUENCE_LENGTH))
ss.setdefault("recent", deque(maxlen=config.SMOOTHING_WINDOW))
ss.setdefault("glosses", [])
ss.setdefault("last_added", None)
ss.setdefault("cooldown_at", -10 ** 9)
ss.setdefault("frame_i", 0)
ss.setdefault("top", ("-", 0.0))

with st.sidebar:
    st.header("Settings")
    conf_threshold = st.slider("Confidence threshold", 0.0, 1.0,
                               float(config.CONFIDENCE_THRESHOLD), 0.05)
    camera_index = st.number_input("Camera index", 0, 5, int(config.CAMERA_INDEX))
    show_sentence = st.checkbox("Build Albanian sentence", value=True)
    if st.button("Clear sentence"):
        ss.glosses, ss.last_added = [], None
    st.divider()
    st.caption("Model classes: " + ", ".join(map(str, model.classes_)))

col_cam, col_info = st.columns([2, 1])
with col_cam:
    run = st.checkbox("Start camera", value=False)
    frame_slot = st.empty()
with col_info:
    hand_slot = st.empty()
    guess_slot = st.empty()
    conf_slot = st.empty()
    st.divider()
    st.subheader("Recognised signs")
    gloss_slot = st.empty()
    st.subheader("Sentence")
    sentence_slot = st.empty()


def render_info(has_hand):
    label, conf = ss.top
    hand_slot.markdown(f"**HAND:** {':green[YES]' if has_hand else ':red[NO]'}")
    guess_slot.metric("Guess", label)
    conf_slot.progress(min(max(conf, 0.0), 1.0), text=f"Confidence {conf*100:.0f}%")
    gloss_slot.write(" · ".join(ss.glosses) or "—")
    if show_sentence:
        sentence_slot.info(glosses_to_sentence(ss.glosses) or "—")
    else:
        sentence_slot.write("(off)")


render_info(False)

if run:
    cam_arg = (int(camera_index), cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (int(camera_index),)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        st.error(f"Cannot open camera index {camera_index}. Try another index in the sidebar.")
    else:
        while run and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Lost the camera feed.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            pose_landmarks = pose_tracker.get(rgb)
            has_hand = bool(results.multi_hand_landmarks)
            ss.frame_i += 1

            if has_hand:
                for lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )
                ss.buffer.append(
                    extract_frame_features(results.multi_hand_landmarks,
                                           results.multi_handedness,
                                           pose_landmarks)
                )
            else:
                ss.buffer.clear()
                ss.recent.clear()
                ss.top = ("-", 0.0)

            if len(ss.buffer) == config.SEQUENCE_LENGTH and \
                    ss.frame_i % config.PREDICT_EVERY_N_FRAMES == 0:
                x = sequence_to_features(list(ss.buffer)).reshape(1, -1)
                proba = model.predict_proba(x)[0]
                k = int(np.argmax(proba))
                label, conf = str(model.classes_[k]), float(proba[k])
                ss.top = (label, conf)

                if conf >= conf_threshold and label != config.BACKGROUND_LABEL:
                    ss.recent.append(label)
                    cand, votes = Counter(ss.recent).most_common(1)[0]
                    if votes >= VOTE_MIN and cand != ss.last_added and \
                            (ss.frame_i - ss.cooldown_at) > config.WORD_COOLDOWN_FRAMES:
                        ss.glosses.append(cand)
                        ss.last_added = cand
                        ss.cooldown_at = ss.frame_i
                else:
                    ss.recent.clear()

            frame_slot.image(frame, channels="BGR", use_column_width=True)
            render_info(has_hand)

        cap.release()
