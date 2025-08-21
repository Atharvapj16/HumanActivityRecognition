# video_data_generator.py
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.utils import Sequence

class VideoDataGenerator(Sequence):
    def __init__(self, video_paths, labels, batch_size, dim, n_classes, shuffle=True):
        self.video_paths = video_paths
        self.labels = labels
        self.batch_size = batch_size
        self.dim = dim
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.video_paths))

    def __len__(self):
        return int(np.floor(len(self.video_paths) / self.batch_size))

    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size: (index + 1) * self.batch_size]
        video_paths_batch = [self.video_paths[k] for k in batch_indexes]
        labels_batch = [self.labels[k] for k in batch_indexes]
        videos = self.__data_generation(video_paths_batch)
        return videos, np.array(labels_batch)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __data_generation(self, video_paths):
        videos = []
        for video_path in video_paths:
            video = self.load_video(video_path)
            videos.append(video)
        return np.array(videos)

    def load_video(self, video_path):
        # Load the video file
        cap = cv2.VideoCapture(video_path)
        frames = []
        while len(frames) < self.dim[0]:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (self.dim[1], self.dim[2]))
            frame = frame / 255.0  
            frames.append(frame)
      
        while len(frames) < self.dim[0]:
            frames.append(np.zeros((self.dim[1], self.dim[2], 3)))
        cap.release()
        return np.array(frames)

def preprocess_video(video_path, target_size=(64, 64, 64)):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < target_size[0]:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (target_size[1], target_size[2])) 
        frame = frame / 255.0  
        frames.append(frame)
    cap.release()
    while len(frames) < target_size[0]:
        frames.append(np.zeros((target_size[1], target_size[2], 3)))  
    return np.array(frames)
