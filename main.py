import cv2
import numpy as np
import time
from collections import deque

# ---------------- CONFIG ----------------
SAFE_THR = 0.12
MEDIUM_THR = 0.28
SMOOTH_WINDOW = 20        # frames
DECISION_HOLD = 3         # seconds
# ---------------------------------------

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

fgbg = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=50,
    detectShadows=False
)

density_history = deque(maxlen=SMOOTH_WINDOW)
last_state = "SAFE"
state_lock_time = time.time()

def get_density(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Motion / foreground
    fg = fgbg.apply(frame)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

    # Texture (for photos)
    edges = cv2.Canny(gray, 50, 150)

    combined = cv2.bitwise_or(fg, edges)

    kernel = np.ones((5,5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    occupied = np.count_nonzero(combined)
    total = combined.shape[0] * combined.shape[1]

    return occupied / total

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    density = get_density(frame)
    density_history.append(density)

    avg_density = sum(density_history) / len(density_history)

    # Decision logic with lock
    new_state = last_state

    if avg_density < SAFE_THR:
        new_state = "SAFE"
    elif avg_density < MEDIUM_THR:
        new_state = "MEDIUM"
    else:
        new_state = "OVER CROWDED"

    if new_state != last_state:
        if time.time() - state_lock_time > DECISION_HOLD:
            last_state = new_state
            state_lock_time = time.time()

    # UI
    color = (0,255,0) if last_state=="SAFE" else (0,255,255) if last_state=="MEDIUM" else (0,0,255)

    cv2.rectangle(frame, (0,0), (640,70), color, -1)
    cv2.putText(frame, f"QUEUE STATUS: {last_state}", (20,45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    cv2.imshow("Real-Time Queue Density Indicator", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
