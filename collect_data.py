import cv2
import numpy as np
import os
import mediapipe as mp

# ====== KONFIGURASI ======
gestures = ["kamu", "lagi", "apa", "aku", "makan",
            "tolong", "hallo", "terima kasih", "maaf", "ya"]   # daftar gesture yang akan direkam

num_sequences = 50          # jumlah variasi gerakan per kelas
sequence_length = 30        # jumlah frame tiap sequence
save_path = "dataset"       # folder dataset

# ====== SETUP FOLDER ======
for gesture in gestures:
    os.makedirs(os.path.join(save_path, gesture), exist_ok=True)

# ====== MEDIAPIPE ======
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

for gesture in gestures:
    print(f"=== Mulai rekam gesture: {gesture} ===")
    for seq in range(num_sequences):
        frames = []
        print(f"Rekam {gesture} sequence ke-{seq+1}/{num_sequences}")

        # Countdown sebelum rekam
        for t in range(2, 0, -1):
            ret, f = cap.read()
            f = cv2.flip(f, 1)
            cv2.putText(f, f"Siap.. {t}", (100, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            cv2.imshow("Collect Dataset", f)
            cv2.waitKey(800)

        # Mulai capture sequence frame
        for frame_idx in range(sequence_length):
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            landmarks = []
            if result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks:
                    for lm in hand.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    mp_draw.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS)

            if landmarks:
                frames.append(landmarks)

            cv2.putText(frame, f"{gesture} seq {seq+1}/{num_sequences}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)
            cv2.imshow("Collect Dataset", frame)
            cv2.waitKey(1)

        npy_path = os.path.join(save_path, gesture, f"{gesture}_{seq}.npy")
        np.save(npy_path, np.array(frames))
        np.savetxt("data.txt",np.array(frames))
        print(f"Sequence {seq+1} untuk {gesture} tersimpan!")

print("=== SEMUA DATA SELESAI DIREKAM ===")
cap.release()
cv2.destroyAllWindows()
