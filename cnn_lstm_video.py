from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout

def build_cnn_lstm_model(num_classes):
    model = Sequential([
        TimeDistributed(Conv2D(32, (3,3), activation='relu'), input_shape=(30, 112, 112, 3)),
        TimeDistributed(MaxPooling2D((2,2))),
        TimeDistributed(Conv2D(64, (3,3), activation='relu')),
        TimeDistributed(MaxPooling2D((2,2))),
        TimeDistributed(Flatten()),
        LSTM(64),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return model
