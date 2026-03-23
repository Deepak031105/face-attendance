import cv2
import os
import re

# ---------------- SANITIZE NAME ----------------
def sanitize_name(name):
    return re.sub(r'[^\w]', '', name)

# ---------------- INPUT ----------------
name = input("Enter your name: ")
name = sanitize_name(name)

# ---------------- FOLDER SETUP ----------------
faces_folder = "faces"
person_folder = os.path.join(faces_folder, name)
os.makedirs(person_folder, exist_ok=True)

# ---------------- FACE DETECTOR ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
img_count = 0
MAX_IMAGES = 50

print("[INFO] Press 'q' to stop capturing")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))  # IMPORTANT
        img_path = os.path.join(person_folder, f"{name}_{img_count}.jpg")
        cv2.imwrite(img_path, face)
        img_count += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Face Registration", frame)

    if cv2.waitKey(1) & 0xFF == ord('q') or img_count >= MAX_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()

print(f"[INFO] Collected {img_count} images for {name}")