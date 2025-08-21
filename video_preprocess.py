import cv2
import os
import numpy as np

dataset_path = r"C:\Users\user\Desktop\BEFinalYearProject\TempDataset"
output_path = r"C:\Users\user\Desktop\BEFinalYearProject\processed_frames"


os.makedirs(output_path, exist_ok=True)


frame_size = (112, 112)
max_frames = 30


for class_name in os.listdir(dataset_path):
    class_folder = os.path.join(dataset_path, class_name)
    if not os.path.isdir(class_folder):
        continue

    output_class_folder = os.path.join(output_path, class_name)
    os.makedirs(output_class_folder, exist_ok=True)

    for video_file in os.listdir(class_folder):
        if video_file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
            video_path = os.path.join(class_folder, video_file)
            cap = cv2.VideoCapture(video_path)

            frames = []
            count = 0
            while count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, frame_size)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = frame / 255.0 
                frames.append(frame)
                count += 1
            cap.release()

            if len(frames) == max_frames:
                frames_array = np.array(frames)
                output_file = os.path.join(output_class_folder, os.path.splitext(video_file)[0] + '.npy')
                np.save(output_file, frames_array)
                print(f"✅ Saved: {output_file}")
            else:
                print(f"❌ Skipped (not enough frames): {video_path}")
