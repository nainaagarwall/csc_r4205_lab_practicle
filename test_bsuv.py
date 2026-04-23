import cv2
import numpy as np
import os

# Fallback "BSUV-like" (since real BSUV setup is heavy)
# This uses advanced background averaging (CPU friendly)

frame_folder = "../frames"
frame_files = sorted(os.listdir(frame_folder))

# Load first frame as base background
background = None

for i, file in enumerate(frame_files):
    frame = cv2.imread(os.path.join(frame_folder, file))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if background is None:
        background = gray.astype("float")
        continue

    # Update background slowly
    cv2.accumulateWeighted(gray, background, 0.01)

    # Difference
    diff = cv2.absdiff(gray, cv2.convertScaleAbs(background))

    # Threshold
    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    # Clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    cv2.imshow("Frame", frame)
    cv2.imshow("BSUV-like Mask", mask)

    if cv2.waitKey(100) & 0xFF == 27:
        break

cv2.destroyAllWindows()