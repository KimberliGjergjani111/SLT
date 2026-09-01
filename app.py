"""
Streamlit website for the LGJA translator (local demo).

Runs the SAME segment-then-classify recognition as 04_realtime_translator.py -
both share lgja_recognizer.py so they can't drift apart. The camera is opened
on the machine running Streamlit, so use this on your own laptop during the
defense (`streamlit run app.py`). Real browser-camera deployment is a Phase C
upgrade (streamlit-webrtc).

Tips: sit back so head + hands both fit; avoid a bright window behind you; sign
one word, pause (or lower your hand), then the next.
"""

import pickle

import cv2
import streamlit as st
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config
from lgja_features import extract_frame_features
from lgja_recognizer import SignSegmenter, classify_motion, is_accepted
from gloss_to_sentence import glosses_to_sentence

st.set_page_config(page_title="Albanian Sign Language Translator", layout="wide")
st.title("🇦🇱 Përkthyes i Gjuhës së Shenjave Shqipe (LGJA)")
st.caption("Bëj një shenjë, ndalo pak (ose ule dorën), pastaj shenjën tjetër. "
           "Njohja ndodh një herë për çdo shenjë të përfunduar.")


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


model = load_model()
hands = get_hands()

ss = st.session_state
if "seg" not in ss:
    ss.seg = SignSegmenter()
ss.setdefault("glosses", [])
ss.setdefault("last_added", None)
ss.setdefault("frame_i", 0)
ss.setdefault("last_finalized_at", -10 ** 9)
ss.setdefault("result", ("-", "off"))  # (text, kind) kind in off|ok|reject|short

with st.sidebar:
    st.header("Cilësimet")
    camera_index = st.number_input("Indeksi i kamerës", 0, 5, int(config.CAMERA_INDEX))
    if st.button("Pastro fjalinë"):
        ss.glosses, ss.last_added = [], None
    st.divider()
    st.caption("Klasat e modelit: " + ", ".join(map(str, model.classes_)))
    st.caption(f"Prag pranimi: {config.ACCEPT_THRESHOLD:.2f} · Prag diference: {config.MARGIN_THRESHOLD:.2f}")

col_cam, col_info = st.columns([2, 1])
with col_cam:
    run = st.checkbox("Ndiz kamerën", value=False)
    frame_slot = st.empty()
with col_info:
    state_slot = st.empty()
    result_slot = st.empty()
    st.divider()
    st.subheader("Shenjat e njohura")
    gloss_slot = st.empty()
    st.subheader("Fjalia")
    sentence_slot = st.empty()


def render_info(state_txt):
    state_slot.caption(state_txt)
    text, kind = ss.result
    if kind == "ok":
        result_slot.success(text)
    elif kind == "reject":
        result_slot.warning(text)
    elif kind == "short":
        result_slot.caption(text)
    else:
        result_slot.info(text)
    gloss_slot.write(" · ".join(ss.glosses) or "—")
    sentence_slot.info(glosses_to_sentence(ss.glosses) or "—")


render_info("kamera fikur")

if run:
    cam_arg = (int(camera_index), cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (int(camera_index),)
    cap = cv2.VideoCapture(*cam_arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        st.error(f"Nuk hapet kamera me indeks {camera_index}. Provo një indeks tjetër majtas.")
    else:
        while run and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Humbi lidhja me kamerën.")
                break

            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            has_hand = bool(results.multi_hand_landmarks)
            ss.frame_i += 1

            feat = None
            if has_hand:
                for lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )
                feat = extract_frame_features(results.multi_hand_landmarks, results.multi_handedness)

            finished = ss.seg.update(has_hand, feat)

            if finished and (ss.frame_i - ss.last_finalized_at) > config.FINALIZE_DEBOUNCE_FRAMES:
                out = classify_motion(model, ss.seg.motion)
                ss.last_finalized_at = ss.frame_i
                if out is None:
                    ss.result = ("Lëvizje shumë e shkurtër.", "short")
                else:
                    label, p1, margin = out
                    if is_accepted(label, p1, margin):
                        ss.result = (f"{label}  ·  besueshmëri {p1*100:.0f}%  ·  diferencë {margin*100:.0f}%", "ok")
                        if label != ss.last_added:
                            ss.glosses.append(label)
                            ss.last_added = label
                    elif label == config.BACKGROUND_LABEL:
                        ss.result = ("Nuk u njoh asnjë shenjë (background).", "reject")
                    else:
                        ss.result = (f"E pasigurt — ngjan me '{label}' por jo mjaftueshëm "
                                     f"(besueshmëri {p1*100:.0f}%, diferencë {margin*100:.0f}%).", "reject")
                ss.seg.reset()
            elif finished:
                ss.seg.reset()

            state_txt = (f"po shenjohet... {len(ss.seg.motion)} kuadro" if (has_hand and ss.seg.moved_enough)
                         else "dora gati — fillo shenjën" if has_hand else "s'ka dorë në kuadër")

            frame_slot.image(frame, channels="BGR", use_container_width=True)
            render_info(state_txt)

        cap.release()
