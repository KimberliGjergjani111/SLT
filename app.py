"""
Streamlit website for the LGJA translator (local demo).

Runs the SAME recognition logic as 04_realtime_translator.py, in a browser page.
The camera is opened on the machine running Streamlit, so use this on your own
laptop during the defense (`streamlit run app.py`). Browser-camera / real
deployment is a Phase C upgrade (streamlit-webrtc).

Segmentation: raise hand -> sign -> lower hand triggers recognition of the
whole motion as one sign.
"""

import pickle

import cv2
import numpy as np
import streamlit as st
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_sequence_features import sequence_to_features
from gloss_to_sentence import glosses_to_sentence

HAND_ABSENT_FRAMES_TO_FINALIZE = 5

st.set_page_config(page_title="Albanian Sign Language Translator", layout="wide")
st.title("🇦🇱 Përkthyes i Gjuhës së Shenjave Shqipe (LGJA)")
st.caption("Sequence-based recognition — captures the whole motion of a sign, "
           "not a single frozen frame. Raise your hand, sign, then lower it.")


@st.cache_resource
def load_model():
    with open(config.MODEL_FILE, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_hands():
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )


model = load_model()
hands = get_hands()

for key, default in [
    ("motion_frames", []),
    ("absent_count", 0),
    ("glosses", []),
    ("last_pred", ("—", 0.0)),
]:
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.header("Settings")
    conf_threshold = st.slider("Confidence threshold", 0.0, 1.0,
                               float(config.CONFIDENCE_THRESHOLD), 0.05)
    camera_index = st.number_input("Camera index", 0, 5, int(config.CAMERA_INDEX))
    show_sentence = st.checkbox("Build Albanian sentence", value=True)
    if st.button("Clear sentence"):
        st.session_state.glosses = []
        st.session_state.motion_frames = []
    st.divider()
    st.write("**Model classes**")
    st.write(", ".join(map(str, model.classes_)))

col_cam, col_info = st.columns([2, 1])
with col_cam:
    run = st.checkbox("Start camera", value=False)
    frame_slot = st.empty()
with col_info:
    sign_slot = st.empty()
    conf_slot = st.empty()
    st.divider()
    st.subheader("Recognised signs")
    gloss_slot = st.empty()
    st.subheader("Sentence")
    sentence_slot = st.empty()


def render_sidebar_info():
    label, conf = st.session_state.last_pred
    sign_slot.metric("Last sign", label)
    conf_slot.progress(min(max(conf, 0.0), 1.0), text=f"Confidence {conf*100:.0f}%")
    gloss_slot.write(" · ".join(st.session_state.glosses) or "—")
    if show_sentence:
        sentence_slot.info(glosses_to_sentence(st.session_state.glosses) or "—")
    else:
        sentence_slot.write("(sentence builder off)")


render_sidebar_info()

if run:
    cam_arg = (int(camera_index), cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (int(camera_index),)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        st.error(f"Cannot open camera index {camera_index}. Try a different index in the sidebar.")
    else:
        while run and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Lost the camera feed.")
                break

            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            has_hand = bool(results.multi_hand_landmarks)

            if has_hand:
                st.session_state.absent_count = 0
                for lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )
                st.session_state.motion_frames.append(
                    extract_frame_features(results.multi_hand_landmarks,
                                           results.multi_handedness)
                )
            else:
                st.session_state.absent_count += 1
                frames = st.session_state.motion_frames
                if frames and st.session_state.absent_count >= HAND_ABSENT_FRAMES_TO_FINALIZE:
                    if len(frames) >= config.MIN_FRAMES_PER_GESTURE:
                        feats = sequence_to_features(frames).reshape(1, -1)
                        proba = model.predict_proba(feats)[0]
                        i = int(np.argmax(proba))
                        label, conf = str(model.classes_[i]), float(proba[i])
                        st.session_state.last_pred = (label, conf)
                        if conf >= conf_threshold and label != config.BACKGROUND_LABEL:
                            g = st.session_state.glosses
                            if not g or g[-1] != label:
                                g.append(label)
                    st.session_state.motion_frames = []

            frame_slot.image(frame, channels="BGR", use_container_width=True)
            render_sidebar_info()

        cap.release()
