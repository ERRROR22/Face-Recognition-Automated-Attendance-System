import cv2
import face_recognition
import pickle
import os
from datetime import datetime
import pandas as pd

ENCODINGS_FILE = "encodings.pkl"
ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")

if not os.path.exists(ATTENDANCE_DIR):
    os.makedirs(ATTENDANCE_DIR)

with open(ENCODINGS_FILE, "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")

    if not os.path.exists(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_excel(ATTENDANCE_FILE, index=False)

    df = pd.read_excel(ATTENDANCE_FILE)

    if not ((df["Name"] == name) & (df["Date"] == today)).any():
        new_row = {"Name": name, "Date": today, "Time": time_now}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[ATTENDANCE] Marked for {name}")
    else:
        print(f"[INFO] Attendance already marked for {name}")

video = cv2.VideoCapture(0)

print("[INFO] Camera started. Press 'Q' to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Unknown"

        if True in matches:
            matched_index = matches.index(True)
            name = known_names[matched_index]
            mark_attendance(name)

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
