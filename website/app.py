
import streamlit as st
import streamlit.components.v1 as components
import cv2
import mediapipe as mp
import numpy as np
import joblib
import av

from pathlib import Path
from collections import deque
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# Page setup
st.set_page_config(
    page_title="AI-Based ISL Detector",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 AI-Based Indian Sign Language Detector")
st.write("Recognize Indian Sign Language using your webcam.")

# Load trained models
BASE_DIR = Path(__file__).resolve().parent.parent

static_model = joblib.load(BASE_DIR / "models" / "isl_model.pkl")
dynamic_model = joblib.load(BASE_DIR / "models" / "dynamic_model_v2.pkl")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def normalize_landmarks(hand_landmarks):
    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )
    points = points - points[0]
    scale = np.max(np.linalg.norm(points, axis=1))

    if scale > 0:
        points = points / scale

    return points.flatten()


class ISLProcessor(VideoProcessorBase):

    def __init__(self):
        self.mode = "Static"
        self.sequence = deque(maxlen=30)
        self.detected = deque(maxlen=30)

        self.static_hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        self.dynamic_hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def set_mode(self, mode):
        if self.mode != mode:
            self.mode = mode
            self.sequence.clear()
            self.detected.clear()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        prediction = "Show your hand"
        confidence = 0.0

        if self.mode == "Static":
            results = self.static_hands.process(rgb)

            features = []

            if results.multi_hand_landmarks:
                detected_hands = results.multi_hand_landmarks

                detected_hands = sorted(
                    detected_hands,
                    key=lambda hand: np.mean(
                        [lm.x for lm in hand.landmark]
                    )
                )

                for hand in detected_hands:
                    for lm in hand.landmark:
                        features.extend([lm.x, lm.y, lm.z])

                    mp_drawing.draw_landmarks(
                        image, hand, mp_hands.HAND_CONNECTIONS
                    )

                if len(detected_hands) == 1:
                    features.extend([0.0] * 63)

                if len(features) == 126:
                    probabilities = static_model.predict_proba(
                        np.array(features).reshape(1, -1)
                    )[0]

                    index = np.argmax(probabilities)
                    confidence = float(probabilities[index])

                    if confidence >= 0.60:
                        prediction = static_model.classes_[index]
                    else:
                        prediction = "Uncertain"

        else:
            results = self.dynamic_hands.process(rgb)

            features = np.zeros(63, dtype=np.float32)
            detected = False

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]

                features = normalize_landmarks(hand)
                detected = True

                mp_drawing.draw_landmarks(
                    image, hand, mp_hands.HAND_CONNECTIONS
                )

            self.sequence.append(features)
            self.detected.append(detected)

            if len(self.sequence) == 30:
                if sum(self.detected) >= 24:
                    data = np.array(self.sequence).flatten().reshape(1, -1)

                    probabilities = dynamic_model.predict_proba(data)[0]
                    index = np.argmax(probabilities)
                    confidence = float(probabilities[index])

                    if confidence >= 0.50:
                        prediction = dynamic_model.classes_[index]
                    else:
                        prediction = "Uncertain"
                else:
                    prediction = "Keep hand visible"

        cv2.putText(
            image,
            f"Sign: {prediction}",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Confidence: {confidence * 100:.1f}%",
            (15, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(image, format="bgr24")


# Website controls
mode = st.radio(
    "Choose detection mode:",
    ["Static", "Dynamic"],
    horizontal=True
)

st.info(
    "Allow camera access when your browser asks for permission."
)

ctx = webrtc_streamer(
    key="isl-detector",
    video_processor_factory=ISLProcessor,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    },
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

if ctx.video_processor:
    ctx.video_processor.set_mode(mode)

st.caption(
    "Static: 7 gestures | Dynamic: 8 gestures | "
    "Total: 15 gestures"
)
