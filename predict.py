# predict.py
import tensorflow as tf
import cv2
import numpy as np
from video_data_generator import preprocess_video
import os

model = tf.keras.models.load_model("activity_recognition_model.h5")

def predict_activity(video_path):
    video = preprocess_video(video_path, target_size=(64, 64, 64)) 
    video = np.expand_dims(video, axis=0) 
    
    predictions = model.predict(video)
    predicted_class_idx = np.argmax(predictions, axis=1)
    
  
    class_names = sorted(os.listdir("C:/Users/user/Desktop/BEFinalYearProject/TempDataset")) 
    predicted_class = class_names[predicted_class_idx[0]]
    
    return predicted_class

video_path = r"C:\Users\user\Desktop\BEFinalYearProject\sample_video.mp4"  
predicted_activity = predict_activity(video_path)
print(f"Predicted Activity: {predicted_activity}")
