import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from gtts import gTTS
import pygame
import os
import time  # ← Tambahan

# ===== MODEL =====
model = load_model("model_reluuuuu.h5")
gestures = ["kamu", "lagi", "apa", "aku", "makan",
            "tolong", "hallo", "terima kasih", "maaf", "ya"]

translation = {
    "kamu": "you",
    "lagi": "are",
    "apa": "what",
    "aku": "I",
    "makan": "eat",
    "tolong": "please",
    "hallo": "hello",
    "terima kasih": "thank you",
    "maaf": "sorry",
    "ya": "yes"
}

sequence_length = 8
sequence = []
last_prediction = ""
confidence_threshold = 0.78

sentence = []
allow_next = True
history_pred = []

# ===== AUDIO =====
os.makedirs("audio_cache", exist_ok=True)
pygame.mixer.init()

def speak(text):
    file = f"audio_cache/{text}.mp3"
    if not os.path.exists(file):
        gTTS(text=text, lang='id').save(file)
    pygame.mixer.music.load(file)
    pygame.mixer.music.play()

# ===== MEDIAPIPE =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.55,
                       min_tracking_confidence=0.70,
                       model_complexity=0)
mp_draw = mp.solutions.drawing_utils

# ===== WEBCAM =====
cap = cv2.VideoCapture(0)
confidence_display = 0.0
frame_counter = 0

# ===== Metrik Performance =====
prev_time = time.time()
fps = 0
latency_ms = 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    landmarks = []

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            for lm in hand.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    if len(landmarks) != 63:
        if len(landmarks) < 63:
            landmarks += [0] * (63 - len(landmarks))
        else:
            landmarks = landmarks[:63]

    sequence.append(landmarks)
    frame_counter += 1
    if frame_counter % 2 != 0:
        cv2.imshow("Realtime BISINDO Gesture", frame)
        continue

    sequence = sequence[-sequence_length:]

    # ===== PREDIKSI =====
    if len(sequence) == sequence_length:
        start = time.time()  # Mulai hitung Latency

        seq_input = np.array(sequence).reshape(1, sequence_length, 63)
        pred = model.predict(seq_input, verbose=0)[0]

        end = time.time()
        latency_ms = (end - start) * 1000  # dalam ms

        idx = np.argmax(pred)
        conf = float(pred[idx])
        confidence_display = conf * 100

        if conf > confidence_threshold:
            predicted_word = gestures[idx]
            history_pred.append(predicted_word)

            if len(history_pred) > 6:
                history_pred = history_pred[-6:]

            if allow_next:
                sentence.append(predicted_word)
                speak(predicted_word)
                allow_next = False
                last_prediction = predicted_word
        else:
            history_pred.clear()
            allow_next = True

    # ===== FPS =====
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # ===== SUBTITLE VISUAL =====
    kalimat_id = " ".join(sentence)
    kalimat_en = " ".join([translation[w] for w in sentence]) if sentence else ""

    if kalimat_id:
        overlay = frame.copy()
        h, w, _ = frame.shape
        cv2.rectangle(overlay, (0, h - 110), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, kalimat_id, (20, h - 45),
                    cv2.FONT_HERSHEY_COMPLEX, 1.25, (255, 255, 255), 3)
        cv2.putText(frame, kalimat_en, (20, h - 15),
                    cv2.FONT_HERSHEY_COMPLEX, 0.83, (0, 255, 255), 2)

    # ===== TAMPILAN INFO =====
    cv2.putText(frame, f"Prediksi: {last_prediction}", (30, 50),
                cv2.FONT_HERSHEY_COMPLEX, 1.1, (255, 255, 255), 3)
    cv2.putText(frame, f"Akurasi: {confidence_display:.2f}%", (30, 90),
                cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 255, 255), 3)
    cv2.putText(frame, f"FPS: {fps:.1f}", (30, 130),
                cv2.FONT_HERSHEY_COMPLEX, 0.9, (100, 255, 100), 2)
    cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (30, 170),
                cv2.FONT_HERSHEY_COMPLEX, 0.9, (100, 255, 255), 2)

    cv2.imshow("Realtime BISINDO Gesture", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        sentence.clear()
        history_pred.clear()
        last_prediction = ""

cap.release()
cv2.destroyAllWindows()
