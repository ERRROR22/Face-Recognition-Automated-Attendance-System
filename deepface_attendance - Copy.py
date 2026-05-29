import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
from deepface import DeepFace
from scipy.spatial.distance import cosine

DATASET_PATH = "dataset"
ATTENDANCE_PATH = "attendance/attendance.xlsx"
os.makedirs("attendance", exist_ok=True)

# -------------------- LOAD DATASET EMBEDDINGS ONCE --------------------
known_embeddings = []
known_names = []

print("[INFO] Loading dataset...")

for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    for img in os.listdir(person_path):
        img_path = os.path.join(person_path, img)

        try:
            embedding = DeepFace.represent(
                img_path=img_path,
                model_name="Facenet",
                detector_backend="opencv",
                enforce_detection=True
            )[0]["embedding"]

            known_embeddings.append(embedding)
            known_names.append(person)
            print(f"[LOADED] {person}")

        except Exception as e:
            print(f"[SKIPPED] {img_path} -> {e}")

# -------------------- ATTENDANCE FUNCTION --------------------
def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")

    if not os.path.exists(ATTENDANCE_PATH):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_excel(ATTENDANCE_PATH, index=False, engine="openpyxl")

    df = pd.read_excel(ATTENDANCE_PATH, engine="openpyxl")

    if not ((df["Name"] == name) & (df["Date"] == today)).any():
        df.loc[len(df)] = [name, today, time_now]
        df.to_excel(ATTENDANCE_PATH, index=False, engine="openpyxl")
        print(f"[ATTENDANCE] Marked for {name}")

# -------------------- CAMERA LOOP --------------------
cap = cv2.VideoCapture(0)
print("Camera started. Press Q to quit.")

THRESHOLD = 0.6   # lower = stricter

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        embedding_objs = DeepFace.represent(
            img_path=frame,
            model_name="Facenet",
            detector_backend="opencv",
            enforce_detection=False
        )

        if not embedding_objs:
            cv2.imshow("DeepFace Attendance System", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        embedding = embedding_objs[0]["embedding"]

        distances = [cosine(embedding, e) for e in known_embeddings]
        min_dist = min(distances)

        if min_dist < THRESHOLD:
            idx = distances.index(min_dist)
            name = known_names[idx]

            mark_attendance(name)

            cv2.putText(
                frame,
                f"{name} ({round(min_dist, 2)})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    except Exception as e:
        print("Frame skipped:", e)

    cv2.imshow("DeepFace Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()














