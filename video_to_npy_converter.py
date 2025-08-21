import os
import numpy as np
import cv2

input_dir = r"C:\Users\user\Desktop\BEFinalYearProject\TempDataset"
output_dir = r"C:\Users\user\Desktop\BEFinalYearProject\TempDataset\npy_data"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for class_name in os.listdir(input_dir):
    class_path = os.path.join(input_dir, class_name)
    if os.path.isdir(class_path):
        for video_file in os.listdir(class_path):
            if video_file.endswith('.mp4'):
                video_path = os.path.join(class_path, video_file)
                output_path = os.path.join(output_dir, f"{class_name}_{video_file.split('.')[0]}.npy")
                
               
                video = cv2.VideoCapture(video_path)
                frames = []
                while video.isOpened():
                    ret, frame = video.read()
                    if not ret:
                        break
                    frame = cv2.resize(frame, (64, 64))  
                    frames.append(frame)
                
                frames = np.array(frames[:64])  
                np.save(output_path, frames)

print("✅ Conversion complete.")
