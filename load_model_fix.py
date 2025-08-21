import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, LSTM

model_path = 'C:/Users/user/Desktop/BEFinalYearProject/har_model.h5'

try:
    model = load_model(model_path, custom_objects={
        'Conv2D': Conv2D,
        'MaxPooling2D': MaxPooling2D,
        'Flatten': Flatten,
        'Dense': Dense,
        'Dropout': Dropout,
        'Input': Input,
        'LSTM': LSTM
    })
    print("✅ Model loaded successfully.")
except Exception as e:
    print("❌ Failed to load model:")
    print(e)
