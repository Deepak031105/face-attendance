import cv2
import numpy as np
import os
import sqlite3
import time
from datetime import datetime

# ---------------- DATABASE SETUP ----------------
conn = sqlite3.connect("attendance.db")
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    date TEXT,
    time TEXT
)
""")

conn.commit()

# ---------------- LOAD CASCADE ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- LBPH RECOGNIZER ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces_folder = "faces"


# ---------------- LOAD TRAINING DATA ----------------
def load_faces():

    faces = []
    labels = []
    names = {}

    label_id = 0

    for person_name in os.listdir(faces_folder):

        person_path = os.path.join(faces_folder, person_name)

        if not os.path.isdir(person_path):
            continue

        names[label_id] = person_name

        for img_name in os.listdir(person_path):

            img_path = os.path.join(person_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, (200, 200))

            faces.append(img)
            labels.append(label_id)

        label_id += 1

    return faces, labels, names


faces, labels, names = load_faces()

if len(faces) == 0:
    print("[ERROR] No face data found")
    exit()

recognizer.train(faces, np.array(labels))

print("[INFO] Model trained successfully")


# ---------------- ATTENDANCE FUNCTION ----------------
def mark_attendance(name):

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    c.execute(
        "SELECT * FROM attendance WHERE name=? AND date=?",
        (name, date)
    )

    result = c.fetchone()

    if result is None:

        c.execute(
            "INSERT INTO attendance (name, date, time) VALUES (?, ?, ?)",
            (name, date, current_time)
        )

        conn.commit()

        print(f"[INFO] Attendance marked for {name}")


# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

last_marked = {}

print("[INFO] Press 'q' to exit")


while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)


    for (x, y, w, h) in faces_detected:

        face_roi = gray[y:y+h, x:x+w]

        face_roi = cv2.resize(face_roi, (200, 200))

        label, confidence = recognizer.predict(face_roi)


        # ---------------- RECOGNIZED ----------------
        if confidence < 70:

            name = names[label]

            current = time.time()

            if name not in last_marked or (current - last_marked[name]) > 30:

                mark_attendance(name)

                last_marked[name] = current


            # ✅ CORRECT ACCURACY FORMULA
            accuracy = round(100 / (1 + confidence / 50), 2)

            text = f"{name} ({accuracy}%)"

            color = (0, 255, 0)


        # ---------------- UNKNOWN ----------------
        else:

            text = "Unknown"

            color = (0, 0, 255)


        # DRAW RECTANGLE
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)


        # SHOW TEXT
        cv2.putText(
            frame,
            text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )


    cv2.imshow("Face Recognition Attendance", frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ---------------- CLEANUP ----------------
cap.release()

cv2.destroyAllWindows()

conn.close()

print("[INFO] Program closed successfully")