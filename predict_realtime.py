import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

model = load_model('activity_recognition_model.h5')

class_labels = ['climb_stairs', 'jump', 'sit', 'stand', 'walk']

cap = cv2.VideoCapture(0)  
frame_size = (112, 112)
sequence_length = 30
frames = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    resized_frame = cv2.resize(frame, frame_size)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    frames.append(rgb_frame)

    
    if len(frames) == sequence_length:
        input_frames = np.array(frames)
        input_frames = np.expand_dims(input_frames, axis=0) 
        prediction = model.predict(input_frames)
        predicted_class = class_labels[np.argmax(prediction)]

      
        cv2.putText(frame, f'Activity: {predicted_class}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

       
        frames.pop(0)

   
    cv2.imshow('Real-Time Activity Recognition', frame)

   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
