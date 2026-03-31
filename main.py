import cv2
from deepface import DeepFace
import os
from datetime import datetime

# Load known faces
path = 'AI-Attendance-System/images'
known_faces = {}

for file in os.listdir(path):
    name = os.path.splitext(file)[0]
    known_faces[name] = os.path.join(path, file)

print("Loaded faces:", list(known_faces.keys()))

# Attendance function (FIXED)
def markAttendance(name):
    file_path = 'Attendance.csv'

    # Create file if not exists with header
    if not os.path.exists(file_path):
        with open(file_path, 'w') as f:
            f.write("Name,Time\n")

    with open(file_path, 'r+') as f:
        data = f.readlines()
        names = [line.split(',')[0].strip() for line in data]

        if name not in names:
            now = datetime.now()
            dtString = now.strftime('%Y-%m-%d %H:%M:%S')

            f.seek(0, os.SEEK_END)  # move pointer to end
            f.write(f"{name},{dtString}\n")

            print(f"📁 Attendance marked for {name}")
        else:
            print(f"⚠️ {name} already marked")

# Start camera
cap = cv2.VideoCapture(0)
cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)

if not cap.isOpened():
    print("❌ Camera not working")
    exit()

frame_count = 0

while True:
    success, frame = cap.read()
    if not success:
        print("❌ Failed to capture frame")
        break

    cv2.imshow('Webcam', frame)

    frame_count += 1

    # Run AI every 30 frames (performance)
    if frame_count % 30 == 0:
        for name, img_path in known_faces.items():
            try:
                result = DeepFace.verify(
                    frame,
                    img_path,
                    enforce_detection=False,
                    distance_metric="cosine"
                )

                print(f"Checking {name}: {result['verified']}")  # DEBUG

                if result['verified']:
                    print(f"✅ Detected: {name}")
                    markAttendance(name)
                    break

            except Exception as e:
                print("Error:", e)

    # Press ENTER to exit
    if cv2.waitKey(1) & 0xFF == 13:
        break

cap.release()
cv2.destroyAllWindows()

print("📁 Attendance saved in Attendance.csv")