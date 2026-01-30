import numpy as np
import os

DATASET_PATH = "dataset"   # ganti kalau folder dataset kamu beda

total_good = 0
total_bad = 0

print("=== CEK DATASET ===")

for gesture in os.listdir(DATASET_PATH):
    folder = os.path.join(DATASET_PATH, gesture)
    if not os.path.isdir(folder):
        continue

    print(f"\n📌 Gesture: {gesture}")
    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        try:
            x = np.load(path, allow_pickle=True)
        except:
            print(f"❌ Tidak bisa dibaca → {path}")
            total_bad += 1
            continue

        if x.shape == (30, 63):
            print(f"✔ BENAR : {file}")
            total_good += 1
        else:
            print(f"❌ SALAH : {file} (shape = {x.shape})")
            total_bad += 1

print("\n=== HASIL ===")
print(f"File benar : {total_good}")
print(f"File salah : {total_bad}")