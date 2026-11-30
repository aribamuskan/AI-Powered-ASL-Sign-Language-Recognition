
import json
from pathlib import Path

import av
import cv2
import pyttsx3
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    RTCConfiguration
)

from src.live_recognition import (
    load_classifier,
    create_detector,
    process_frame
)


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

HISTORY_FILE = BASE_DIR / "dataset" / "processed" / "word_history.json"


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ASL Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: white;
}

h1, h2, h3 {
    color: #ffffff;
}

p, label {
    color: #d1d5db;
}

.card {
    background-color: #1e293b;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 15px;
}

.metric {
    font-size: 30px;
    font-weight: bold;
    color: #38bdf8;
}

.small-text {
    color: #94a3b8;
    font-size: 14px;
}

.stButton button {
    border-radius: 8px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def get_model():

    model, mean, scale, labels = load_classifier()

    return model, mean, scale, labels


# ==========================================
# VIDEO PROCESSOR
# ==========================================

class ASLVideoProcessor:

    def __init__(self):

        self.model, self.mean, self.scale, self.labels = get_model()

        self.detector = create_detector()

        self.latest_letter = None
        self.latest_confidence = 0.0

        self.stable_letter = None
        self.last_candidate = None
        self.stable_count = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        result = process_frame(
            image,
            self.detector,
            self.model,
            self.mean,
            self.scale,
            self.labels
        )

        if result["hand_detected"]:

            letter = result["letter"]
            confidence = float(result["confidence"])

            self.latest_letter = letter
            self.latest_confidence = confidence

            # Stable prediction detection
            if confidence >= 0.60:

                if letter == self.last_candidate:

                    self.stable_count += 1

                else:

                    self.last_candidate = letter
                    self.stable_count = 1

                if self.stable_count >= 12:

                    self.stable_letter = letter

                else:

                    self.stable_letter = None

            else:

                self.last_candidate = None
                self.stable_count = 0
                self.stable_letter = None

            landmarks = result["landmarks"]

            height, width = image.shape[:2]

            # Draw hand landmarks
            for landmark in landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    image,
                    (x, y),
                    5,
                    (0, 255, 100),
                    -1
                )

            # Draw hand connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12),
                (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (17, 18), (18, 19), (19, 20),
                (0, 17)
            ]

            for start, end in connections:

                x1 = int(landmarks[start].x * width)
                y1 = int(landmarks[start].y * height)

                x2 = int(landmarks[end].x * width)
                y2 = int(landmarks[end].y * height)

                cv2.line(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (255, 150, 0),
                    2
                )

            # Prediction background
            cv2.rectangle(
                image,
                (10, 10),
                (370, 112),
                (20, 30, 45),
                -1
            )

            # Predicted letter
            cv2.putText(
                image,
                f"Letter: {letter}",
                (25, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 100),
                2
            )

            # Confidence
            cv2.putText(
                image,
                f"Confidence: {confidence * 100:.1f}%",
                (25, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Stability status
            status = (
                "STABLE - READY TO ADD"
                if self.stable_letter
                else "Hold gesture steady..."
            )

            cv2.putText(
                image,
                status,
                (25, 104),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255) if self.stable_letter else (220, 220, 220),
                1
            )

        else:

            self.latest_letter = None
            self.latest_confidence = 0.0

            self.last_candidate = None
            self.stable_count = 0
            self.stable_letter = None

            cv2.putText(
                image,
                "Show your hand to the camera",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def __del__(self):

        try:
            self.detector.close()

        except Exception:
            pass


# ==========================================
# HISTORY FUNCTIONS
# ==========================================

def load_history():

    if HISTORY_FILE.exists():

        try:

            with open(HISTORY_FILE, "r", encoding="utf-8") as file:

                return json.load(file)

        except Exception:

            return []

    return []


def save_history(word):

    history = load_history()

    history.append({
        "word": word,
        "date": str(
            __import__("datetime").datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )
    })

    HISTORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4
        )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🤟 ASL Recognition")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🤟 Live Recognition",
        "✍️ Word Builder",
        "📜 History",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-Powered American Sign Language Alphabet Recognition System"
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.title("🤟 ASL Sign Language Recognition")

    st.markdown(
        "### AI-Powered Hand Gesture Recognition System"
    )

    st.write(
        "This system recognizes American Sign Language "
        "alphabet gestures using computer vision and deep learning."
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown("""
        <div class="card">
            <div class="metric">24</div>
            <p>ASL Letters</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="card">
            <div class="metric">63</div>
            <p>Hand Features</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="card">
            <div class="metric">ANN</div>
            <p>Deep Learning Model</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:

        st.markdown("""
        <div class="card">
            <div class="metric">AI</div>
            <p>Computer Vision</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Supported ASL Alphabet")

    letters = [
        "A", "B", "C", "D", "E", "F",
        "G", "H", "I", "K", "L", "M",
        "N", "O", "P", "Q", "R", "S",
        "T", "U", "V", "W", "X", "Y"
    ]

    cols = st.columns(8)

    for index, letter in enumerate(letters):

        with cols[index % 8]:

            st.button(
                letter,
                key=f"home_{letter}",
                disabled=True,
                use_container_width=True
            )

    st.markdown("---")

    st.subheader("How It Works")

    st.markdown("""
    1. Camera captures the user's hand gesture.
    2. MediaPipe detects 21 hand landmarks.
    3. The system extracts 63 numerical features.
    4. The trained ANN model predicts the alphabet letter.
    5. The predicted letter can be used to form words.
    6. Text-to-speech can speak the completed word.
    """)


# ==========================================
# LIVE RECOGNITION PAGE
# ==========================================

elif page == "🤟 Live Recognition":

    st.title("🤟 Live ASL Recognition")

    st.write(
        "Show an ASL alphabet hand gesture in front of your webcam. "
        "The trained ANN model will predict the letter."
    )

    st.info(
        "Allow camera permission when your browser asks. "
        "Keep your hand clearly visible in the camera."
    )

    try:

        webrtc_ctx = webrtc_streamer(
            key="asl-live-recognition",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=ASLVideoProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True,
            rtc_configuration=RTCConfiguration({
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]}
                ]
            })
        )

        st.markdown("---")

        st.subheader("Recognition Instructions")

        st.markdown("""
        - Place one hand in front of the camera.
        - Keep your hand inside the camera frame.
        - Show one ASL alphabet gesture at a time.
        - The predicted letter and confidence appear on the video.
        - Press STOP to turn off the camera.
        """)

    except Exception as error:

        st.error(f"Live recognition error: {error}")

        st.write(
            "Please check that your webcam is connected "
            "and browser camera permission is enabled."
        )


# ==========================================
# WORD BUILDER PAGE
# ==========================================

elif page == "✍️ Word Builder":

    st.title("✍️ Automatic ASL Word Builder")

    st.write(
        "Show ASL alphabet gestures to your webcam. The system recognizes "
        "the letter, and you can add it to your word when it becomes stable."
    )

    if "word" not in st.session_state:

        st.session_state.word = ""

    st.info(
        "Hold one gesture steady until the video displays STABLE. "
        "Then press Add Recognized Letter."
    )

    try:

        word_webrtc_ctx = webrtc_streamer(
            key="asl-word-builder",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=ASLVideoProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True,
            rtc_configuration=RTCConfiguration({
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]}
                ]
            })
        )

    except Exception as error:

        word_webrtc_ctx = None

        st.error(f"Webcam error: {error}")

    processor = (
        word_webrtc_ctx.video_processor
        if word_webrtc_ctx
        else None
    )

    if processor is not None:

        if processor.stable_letter:

            st.success(
                f"Stable letter detected: {processor.stable_letter} "
                f"({processor.latest_confidence * 100:.1f}% confidence)"
            )

        elif processor.latest_letter:

            st.warning(
                f"Current prediction: {processor.latest_letter} — "
                "hold the gesture steady until it becomes stable."
            )

        else:

            st.info("Waiting for a hand gesture...")

    else:

        st.info("Press START above to activate your webcam.")

    if st.button(
        "➕ Add Recognized Letter",
        use_container_width=True
    ):

        if processor is not None and processor.stable_letter:

            st.session_state.word += processor.stable_letter

            st.success(
                f"Added {processor.stable_letter} to your word."
            )

        else:

            st.warning(
                "No stable letter is ready. Hold a clear gesture first."
            )

    st.markdown("---")

    st.subheader("Your Word")

    st.markdown(
        f"""
        <div class="card">
            <div class="metric">
                {st.session_state.word or "..."}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button(
            "🔊 Speak Word",
            use_container_width=True
        ):

            if st.session_state.word:

                try:

                    engine = pyttsx3.init()

                    engine.say(st.session_state.word)

                    engine.runAndWait()

                    engine.stop()

                    save_history(st.session_state.word)

                    st.success(
                        "Word spoken and saved to history!"
                    )

                except Exception as error:

                    st.error(f"Speech error: {error}")

            else:

                st.warning(
                    "First add some letters to create a word."
                )

    with col2:

        if st.button(
            "⌫ Delete Letter",
            use_container_width=True
        ):

            st.session_state.word = st.session_state.word[:-1]

            st.rerun()

    with col3:

        if st.button(
            "🗑️ Clear Word",
            use_container_width=True
        ):

            st.session_state.word = ""

            st.rerun()


# ==========================================
# HISTORY PAGE
# ==========================================

elif page == "📜 History":

    st.title("📜 Recognition History")

    history = load_history()

    if history:

        for item in reversed(history):

            st.markdown(
                f"""
                <div class="card">
                    <h3>{item.get("word", "")}</h3>
                    <p class="small-text">
                        {item.get("date", "")}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:

        st.info("No saved words yet.")


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "ℹ️ About":

    st.title("ℹ️ About This Project")

    st.markdown("""
    ### AI-Powered ASL Sign Language Recognition System

    This project uses Artificial Intelligence and Computer Vision
    to recognize static American Sign Language alphabet gestures.

    ### Technologies Used

    - Python
    - TensorFlow / Keras
    - Artificial Neural Network (ANN)
    - MediaPipe
    - OpenCV
    - NumPy
    - Streamlit
    - Pyttsx3

    ### Model Information

    - 24 static ASL alphabet classes
    - 21 hand landmarks
    - 63 extracted features
    - ANN-based classification

    ### Project Scope

    This version recognizes static alphabet gestures.

    The letters J and Z are excluded because they require movement.
    This is fingerspelling recognition, not complete ASL language
    translation. Dynamic signs and facial expressions can be
    considered for future development.
    """)


# ==========================================
# FOOTER
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "ASL Sign Language Recognition System | FYP Project"
)
