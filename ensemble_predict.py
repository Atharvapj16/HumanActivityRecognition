import streamlit as st
import pandas as pd
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import plotly.graph_objects as go

st.set_page_config(page_title="Activity Recognition", layout="wide")


USERS_FILE = "users.csv"


def load_users():
    if not os.path.exists(USERS_FILE):
        return pd.DataFrame(columns=["username", "password"])
    return pd.read_csv(USERS_FILE)


def save_user(username, password):
    users = load_users()
    if username in users["username"].values:
        return False
    users = pd.concat([users, pd.DataFrame([[username, password]], columns=["username", "password"])], ignore_index=True)
    users.to_csv(USERS_FILE, index=False)
    return True


def sign_up():
    st.title("📝 Sign Up")
    username = st.text_input("Choose a username")
    password = st.text_input("Choose a password", type="password")
    if st.button("Create Account"):
        if username and password:
            success = save_user(username, password)
            if success:
                st.success("Account created! Please login.")
            else:
                st.warning("Username already exists.")
        else:
            st.warning("Fill all fields.")


def login():
    st.title("🔐 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        users = load_users()
        if username in users["username"].values and password == users[users["username"] == username]["password"].values[0]:
            st.session_state.authenticated = True
            st.session_state.username = username
            st.experimental_rerun()
        else:
            st.error("Invalid credentials.")


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False


if not st.session_state.authenticated:
    option = st.sidebar.radio("Select", ["Login", "Sign Up"])
    if option == "Login":
        login()
    else:
        sign_up()
    st.stop()

st.sidebar.success(f"Logged in as: {st.session_state.username}")
st.markdown("""
    <h1 style='text-align: center; color: #003566;'>Multi-model activity recognition using weighted ensemble model</h1>
""", unsafe_allow_html=True)


with st.expander("📋 Step-by-Step Instructions", expanded=True):
    st.markdown("""
    1. **Upload Video** in the first tab.
    2. **Upload Sensor CSV** in the second tab.
    3. **Get Results** in the third tab.
    4. Use the slider to adjust weights between video and sensor inputs.
    """)

video_model_path = "C:/Users/user/Desktop/BEFinalYearProject/activity_recognition_model.h5"
sensor_model_path = "C:/Users/user/Desktop/BEFinalYearProject/lstm_features_model.h5"

@st.cache_resource
def load_models():
    if not os.path.exists(video_model_path) or not os.path.exists(sensor_model_path):
        st.error("Model paths are incorrect!")
        st.stop()
    return load_model(video_model_path), load_model(sensor_model_path)

video_model, sensor_model = load_models()
activity_names = ['climb_stairs', 'jump', 'sit', 'stand', 'walk']
video_input_shape = video_model.input_shape[1:]

def extract_frames(video_path, num_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = max(total // num_frames, 1)
    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (video_input_shape[2], video_input_shape[1]))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = img_to_array(frame) / 255.0
        frames.append(frame)
    cap.release()
    while len(frames) < num_frames:
        frames.append(np.zeros_like(frames[0]))
    return np.array(frames)

def preprocess_sensor_data(df):
    return df[['wx (rad/s)', 'wy (rad/s)', 'wz (rad/s)']].values[np.newaxis, :, :]

tabs = st.tabs(["📹 Video Input", "📈 Sensor Input", "🤖 Combined Prediction"])
video_file = tabs[0].file_uploader("Upload your activity video", type=["mp4", "avi", "mov"], key="video")
sensor_file = tabs[1].file_uploader("Upload sensor CSV data", type=["csv"], key="sensor")

with tabs[2]:
    st.markdown("<h3 style='text-align:center;'>🔍 Prediction Results</h3>", unsafe_allow_html=True)
    if video_file and sensor_file:
        col1, col2 = st.columns([2, 3])

        with col1:
            st.markdown("#### 🎥 Uploaded Video")
            with open("temp_video.mp4", "wb") as f:
                f.write(video_file.read())
            st.video("temp_video.mp4")

        with col2:
            st.markdown("#### 🧠 Predicted Activity")
            video_weight = st.slider("Adjust Weight - Video vs Sensor", 0.0, 1.0, 0.5, 0.05)
            sensor_weight = 1 - video_weight

            sensor_df = pd.read_csv(sensor_file)
            sensor_input = preprocess_sensor_data(sensor_df)
            frames = extract_frames("temp_video.mp4", num_frames=video_input_shape[0])
            frames = np.expand_dims(frames, axis=0)

            video_pred = video_model.predict(frames)[0]
            sensor_pred = sensor_model.predict(sensor_input)[0]
            ensemble_pred = video_weight * video_pred + sensor_weight * sensor_pred
            predicted_class = np.argmax(ensemble_pred)
            predicted_activity = activity_names[predicted_class]
            confidence = ensemble_pred[predicted_class] * 100

            st.success(f"Predicted Activity: {predicted_activity.capitalize()} ✅")
            st.info(f"Confidence: {confidence:.2f}%")

            fig = go.Figure(go.Pie(
                values=[video_weight, sensor_weight],
                labels=['Video', 'Sensor'],
                hole=0.6,
                marker=dict(colors=['#118AB2', '#06D6A0']),
                textinfo='label+percent'
            ))
            fig.update_layout(width=350, height=350, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig)

            st.markdown("### 📄 Sensor Data Preview")
            st.dataframe(sensor_df.head())

    else:
        st.warning("Upload both video and sensor files in the respective tabs before proceeding.")











