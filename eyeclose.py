import cv2
import time
from collections import deque
import mediapipe as mp
import numpy as np

# ---- Beep (Windows). If Beep fails, it will at least trigger the console bell.
def beep_once():
    try:
        import winsound
        winsound.Beep(1200, 600)  # freq=1200Hz, duration=600ms
    except Exception:
        print("\a")  # console bell as fallback

# ---- Mediapipe FaceMesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Eye landmark indices (Mediapipe FaceMesh)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_idxs, W, H):
    def to_xy(i):
        lm = landmarks[i]
        return int(lm.x * W), int(lm.y * H)

    p0 = to_xy(eye_idxs[0])
    p1 = to_xy(eye_idxs[1])
    p2 = to_xy(eye_idxs[2])
    p3 = to_xy(eye_idxs[3])
    p4 = to_xy(eye_idxs[4])
    p5 = to_xy(eye_idxs[5])

    horiz = max(1, abs(p0[0] - p3[0]))
    ear = (abs(p2[1]-p4[1]) + abs(p5[1]-p1[1])) / (2.0 * horiz)
    return ear, [p0, p1, p2, p3, p4, p5]

# ---- Parameters
EAR_CLOSED_THRESH = 0.22
CLOSED_SECONDS    = 5.0
SMOOTHING_FRAMES  = 5

# ---- State
ear_hist = deque(maxlen=SMOOTHING_FRAMES)
closed_start = None
beeped = False

# ---- Camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ Could not open webcam.")
    raise SystemExit

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame. Exiting...")
        break

    H, W = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status_text = "NO FACE"
    closed_duration = 0.0
    avg_ear = None

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        left_ear, left_pts   = eye_aspect_ratio(lm, LEFT_EYE,  W, H)
        right_ear, right_pts = eye_aspect_ratio(lm, RIGHT_EYE, W, H)
        ear = (left_ear + right_ear) / 2.0

        ear_hist.append(ear)
        avg_ear = sum(ear_hist) / len(ear_hist)

        # ---- Draw eyes safely
        for pts in (left_pts, right_pts):
            if len(pts) > 2:  # make sure we have points
                arr = np.array(pts, dtype=np.int32)
                hull = cv2.convexHull(arr)
                cv2.polylines(frame, [hull], True, (0, 255, 0), 1)
                for (x, y) in pts:
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # ---- Logic for open/closed
        if avg_ear < EAR_CLOSED_THRESH:
            if closed_start is None:
                closed_start = time.time()
                beeped = False
            closed_duration = time.time() - closed_start
            status_text = "EYES CLOSED"
            if closed_duration >= CLOSED_SECONDS and not beeped:
                beep_once()
                beeped = True
        else:
            status_text = "EYES OPEN"
            closed_start = None
            beeped = False

    # ---- HUD / Overlay
    cv2.rectangle(frame, (10, 10), (330, 110), (0, 0, 0), -1)
    cv2.putText(frame, f"Status: {status_text}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if status_text.endswith("CLOSED") else (0, 255, 0), 2)

    ear_disp = f"{avg_ear:.3f}" if avg_ear is not None else "--"
    cv2.putText(frame, f"EAR: {ear_disp}  (th={EAR_CLOSED_THRESH})", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Closed Time: {closed_duration:0.1f}s", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.putText(frame, "Press 'q' to quit", (W-220, H-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.imshow("Eye Drowsiness - Mediapipe", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
