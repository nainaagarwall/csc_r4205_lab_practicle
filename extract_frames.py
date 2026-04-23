import cv2
import os

video_path = "104.mp4"   # your video

cap = cv2.VideoCapture(video_path)

os.makedirs("dataset/input", exist_ok=True)

count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # save every 5th frame (IMPORTANT)
    if count % 5 == 0:
        cv2.imwrite(f"dataset/input/frame_{saved:04d}.jpg", frame)
        saved += 1

    count += 1

cap.release()
print("Frames extracted!")