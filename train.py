import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv3D, MaxPooling3D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping
import os
import numpy as np
from video_data_generator import VideoDataGenerator 

dataset_dir = "C:/Users/user/Desktop/BEFinalYearProject/TempDataset" 
train_video_paths = []  
train_labels = [] 

for class_folder in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_folder)
    if os.path.isdir(class_path):
       
        for video_file in os.listdir(class_path):
            if video_file.endswith(".mp4"): 
                video_path = os.path.join(class_path, video_file)
                train_video_paths.append(video_path)
                train_labels.append(class_folder) 
                
print(f"Collected {len(train_video_paths)} video paths and {len(train_labels)} labels.")
if len(train_video_paths) == 0:
    print("No video files found in the dataset.")
else:
    print("Sample video paths:", train_video_paths[:5]) 
    
class_names = sorted(set(train_labels))
label_map = {class_name: idx for idx, class_name in enumerate(class_names)}
train_labels = [label_map[label] for label in train_labels]

train_generator = VideoDataGenerator(
    video_paths=train_video_paths,
    labels=train_labels,
    batch_size=32,
    dim=(64, 64, 64), 
    n_classes=len(class_names),  
    shuffle=True
)

model = Sequential([
    Conv3D(32, (3, 3, 3), activation='relu', input_shape=(64, 64, 64, 3)),
    MaxPooling3D(pool_size=(2, 2, 2)),
    Conv3D(64, (3, 3, 3), activation='relu'),
    MaxPooling3D(pool_size=(2, 2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(class_names), activation='softmax')  
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(monitor='accuracy', patience=5)


history = model.fit(
    train_generator,
    epochs=22,
   
)

model.save("activity_recognition_model.h5")

print("Model training complete and saved as 'activity_recognition_model.h5'")



print(history.history)

