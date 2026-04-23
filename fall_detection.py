import cv2

cap = cv2.VideoCapture("104.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

fgbg = cv2.createBackgroundSubtractorMOG2(
    history=1000,
    varThreshold=50,
    detectShadows=False
)

prev_centers = []
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Foreground mask
    fgmask = fgbg.apply(frame, learningRate=0.005)

    # Clean mask
    fgmask = cv2.medianBlur(fgmask, 5)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
    fgmask = cv2.dilate(fgmask, kernel, iterations=2)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    current_centers = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if 50 < area < 3000:
            x, y, w, h = cv2.boundingRect(cnt)

            cx = x + w // 2
            cy = y + h // 2

            current_centers.append((cx, cy))

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Fall detection
    for (cx, cy) in current_centers:
        for (px, py) in prev_centers:

            if abs(cx - px) < 50:
                if cy - py > 8:
                    cv2.putText(frame, "FALL DETECTED",
                                (cx, cy),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2)

    prev_centers = current_centers

    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", fgmask)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()