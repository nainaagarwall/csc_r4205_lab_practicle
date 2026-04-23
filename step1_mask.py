import cv2

# =========================
# LOAD VIDEO
# =========================
cap = cv2.VideoCapture("naina.mp4")  # change if needed

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# =========================
# BACKGROUND SUBTRACTOR
# =========================
fgbg = cv2.createBackgroundSubtractorMOG2(
    history=1000,
    varThreshold=50,
    detectShadows=False
)

# =========================
# VARIABLES
# =========================
prev_centers = []
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------------
    # FOREGROUND MASK
    # -------------------------
    fgmask = fgbg.apply(frame, learningRate=0.005)

    # -------------------------
    # CLEAN MASK
    # -------------------------
    fgmask = cv2.medianBlur(fgmask, 5)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
    fgmask = cv2.dilate(fgmask, kernel, iterations=2)

    # -------------------------
    # FIND OBJECTS
    # -------------------------
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    current_centers = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # tune this for small garbage
        if 50 < area < 3000:
            x, y, w, h = cv2.boundingRect(cnt)

            cx = x + w // 2
            cy = y + h // 2

            current_centers.append((cx, cy))

            # draw box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # -------------------------
    # FREE FALL DETECTION
    # -------------------------
    for (cx, cy) in current_centers:
        for (px, py) in prev_centers:

            # match object by x proximity
            if abs(cx - px) < 50:

                # check downward motion
                if cy - py > 8:
                    cv2.putText(frame, "FALL DETECTED!",
                                (cx, cy),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 0, 255),
                                2)

    # update previous frame
    prev_centers = current_centers

    # -------------------------
    # DISPLAY
    # -------------------------
    cv2.imshow("Original", frame)
    cv2.imshow("Foreground Mask", fgmask)

    # press ESC to exit
    if cv2.waitKey(30) & 0xFF == 27:
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()