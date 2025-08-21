import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from keras.layers import TimeDistributed, ConvLSTM2D, LSTM, Dense, Flatten

model_path = "C:/Users/user/Desktop/BEFinalYearProject/activity_recognition_model.h5"



model = load_model(model_path)


# Define the list of activity classes your model predicts
activity_names = ['climb_stairs', 'jump', 'sit', 'stand', 'walk']

# === Get model input shape ===
input_shape = model.input_shape[1:]  # Example: (30, 64, 64, 3)

# === Helper function to extract and preprocess frames ===
def extract_frames(video_path, num_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = max(total_frames // num_frames, 1)

    for i in range(num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (input_shape[2], input_shape[1]))  # (width, height)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = img_to_array(frame) / 255.0
        frames.append(frame)

    cap.release()

    while len(frames) < num_frames:
        frames.append(np.zeros_like(frames[0]))

    return np.array(frames)

# === Streamlit UI ===
st.set_page_config(page_title="Activity Recognition from Video", layout="wide")
st.markdown("<h1 style='text-align: center;'>Activity Recognition from Video</h1>", unsafe_allow_html=True)

# Upload Area
st.markdown("### Upload Video")
uploaded_file = st.file_uploader("", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Show file name
    st.markdown(f"**{uploaded_file.name}**")

    # Save temporarily
    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.read())

    col1, col2 = st.columns([1, 1])

    with col1:
        st.video("temp_video.mp4")

    with col2:
        with st.spinner("Processing..."):
            frames = extract_frames("temp_video.mp4", num_frames=input_shape[0])
            frames = np.expand_dims(frames, axis=0)  # Add batch dimension
            prediction = model.predict(frames)[0]  # Get the prediction array
            predicted_class = np.argmax(prediction)
            predicted_activity = activity_names[predicted_class]
            confidence = prediction[predicted_class] * 100  # Confidence in percentage

        st.markdown("### Predicted Activity")
        st.markdown(f"<h1 style='color: black;'>{predicted_activity.capitalize()}</h1>", unsafe_allow_html=True)
        st.markdown(f"**Confidence:** {confidence:.2f} %")




