"""
Phase 1 sanity check: is the camera working and is MediaPipe detecting hands?
Run this first whenever something breaks. Press 'q' to quit.
"""

import cv2
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles

import config

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=config.MAX_NUM_HANDS,
    model_complexity=config.HAND_MODEL_COMPLEXITY,
    min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
)

cam_arg = (config.CAMERA_INDEX, cv2.CAP_DSHOW) if config.USE_DIRECTSHOW else (config.CAMERA_INDEX,)
cap = cv2.VideoCapture(*cam_arg)

if not cap.isOpened():
    raise SystemExit(
        f"Could not open camera index {config.CAMERA_INDEX}. "
        f"Set the LGJA_CAMERA environment variable to 0 or 1 and retry."
    )

print(f"Camera {config.CAMERA_INDEX} open. Press 'q' in the window to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    frame = cv2.flip(frame, 1)
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                              results.multi_handedness):
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )
            wrist = hand_landmarks.landmark[0]
            side = handedness.classification[0].label
            print(f"{side:>5} wrist -> x:{wrist.x:.3f} y:{wrist.y:.3f} z:{wrist.z:.3f}")

    cv2.imshow("LGJA Landmark Tracking - Phase 1 Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
