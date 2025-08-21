import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score
from sklearn.exceptions import UndefinedMetricWarning
import warnings


warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


model = load_model("activity_recognition_model.h5")

test_videos = [
    ("a7.mp4", "climb_stairs"),
    ("sample_video.mp4", "jump"),
    ("atharvastand.mp4", "stand"),
    ("a8.mp4", "walk")
]


activity_names = ["climb_stairs", "jump", "sit", "stand", "walk"]
label_map = {name: idx for idx, name in enumerate(activity_names)}
reverse_label_map = {v: k for k, v in label_map.items()}


def preprocess_video(video_path, target_frames=64, size=(64, 64)):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, size)
        frame = frame / 255.0
        frames.append(frame)
    cap.release()

    
    if len(frames) < target_frames:
        frames += [np.zeros_like(frames[0])] * (target_frames - len(frames))
    else:
        frames = frames[:target_frames]

    return np.array(frames)

y_true = []
y_pred = []


for filename, true_label in test_videos:
    path = os.path.join("C:/Users/user/Desktop/BEFinalYearProject", filename)
    video_frames = preprocess_video(path)
    input_data = np.expand_dims(video_frames, axis=0)

    prediction = model.predict(input_data)[0]
    predicted_label = np.argmax(prediction)
    predicted_name = reverse_label_map[predicted_label]

    y_true.append(label_map[true_label])
    y_pred.append(predicted_label)

    print("\n====================")
    print(f"Video: {filename}")
    print(f"True Label: {true_label}")
    print(f"Predicted : {predicted_name}")
    print(f"Confidence: {prediction[predicted_label]:.4f}")

# Metrics
print("\n=== Evaluation Metrics ===")
accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy : {accuracy:.2f}\n")

print(classification_report(
    y_true, y_pred,
    target_names=activity_names,
    zero_division=0
))


from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, xticklabels=activity_names, yticklabels=activity_names, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()






