import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

DATA_PATH = "dataset"

# ====== DAFTAR GESTURE ======
gestures = ["kamu", "lagi", "apa", "aku", "makan",
            "tolong", "hallo", "terima kasih", "maaf", "ya"]   # total 10 kelas

sequence_length = 30

# ====== LOAD DATASET ======
X, y = [], []
for idx, gesture in enumerate(gestures):
    gesture_folder = os.path.join(DATA_PATH, gesture)
    for file in os.listdir(gesture_folder):
        file_path = os.path.join(gesture_folder, file)
        sequence = np.load(file_path, allow_pickle=True)

        # hanya ambil sequence lengkap (30 frame)
        if len(sequence) == sequence_length:
            X.append(sequence)
            y.append(idx)

X = np.array(X)
y = to_categorical(np.array(y), num_classes=len(gestures))

# ====== SPLIT TRAIN & TEST ======
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, shuffle=True
)

# ====== MODEL LSTM ======
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(sequence_length, X.shape[2])))
model.add(LSTM(64))
model.add(Dense(32, activation="tanh"))
model.add(Dense(len(gestures), activation="softmax"))  # output 10 kelas

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# ====== TRAINING ======
history = model.fit(
    X_train, y_train,
    epochs=70,
    validation_data=(X_test, y_test),
    batch_size=16

)

# ====== SAVE MODEL ======
model.save("model_Tanh.h5")
print("Model tersimpan sebagai model_tanh.h5")
