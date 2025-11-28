import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np
import time
import pandas as pd
from datetime import datetime
import os

# ---------------------- NEW: NAME INPUT ------------------------
user_name = input("Enter your name: ")

# ---------------------- NEW: EXCEL FILE SETUP ------------------
EXCEL_FILE = "records.xlsx"

# Create file if doesn't exist
if not os.path.exists(EXCEL_FILE):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_excel(EXCEL_FILE, index=False)

# ------------------ Existing Code ------------------------------

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

FACE_NOT_DETECTED_MESSAGE = "NO FACE! Please show your face to continue."

MOUTH_CORNER_INDICES = [291, 61]
FACE_SIDE_INDICES = [356, 127]

SMILE_INCREASE_PERCENTAGE = 0.15
NEUTRAL_SFR_THRESHOLD = 0.0

SMILE_REQUIRED_DURATION_SECONDS = 2.0
SMILE_START_TIME = None

CALIBRATION_FRAMES_REQUIRED = 10
neutral_values = []

NEUTRAL_SFR = 0.0
IS_CALIBRATED = False
VERIFIED = False

def calculate_distance(p1, p2):
    return dist.euclidean(p1, p2)

def calculate_sfr(mouth_coords, face_coords):
    mouth_width = calculate_distance(mouth_coords[0], mouth_coords[1])
    face_width = calculate_distance(face_coords[0], face_coords[1])
    if face_width < 1e-6:
        return 0.0
    return mouth_width / face_width

cap = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    recent_sfr = []
    MAX_SAMPLES = 5

    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    while cap.isOpened():

        if VERIFIED:
            break

        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mouth_coords, face_coords = [], []
                h, w, _ = image.shape

                for i, indices in enumerate([MOUTH_CORNER_INDICES, FACE_SIDE_INDICES]):
                    for index in indices:
                        lm = face_landmarks.landmark[index]
                        x, y = int(lm.x * w), int(lm.y * h)
                        if i == 0:
                            mouth_coords.append((x, y))
                            cv2.circle(image, (x, y), 3, (0, 255, 255), -1)
                        else:
                            face_coords.append((x, y))
                            cv2.circle(image, (x, y), 3, (255, 0, 255), -1)

                current_sfr = calculate_sfr(mouth_coords, face_coords)
                recent_sfr.append(current_sfr)
                if len(recent_sfr) > MAX_SAMPLES:
                    recent_sfr.pop(0)
                current_sfr = np.mean(recent_sfr)

                if not IS_CALIBRATED:
                    neutral_values.append(current_sfr)
                    if len(neutral_values) >= CALIBRATION_FRAMES_REQUIRED:
                        NEUTRAL_SFR = float(np.median(neutral_values))
                        NEUTRAL_SFR_THRESHOLD = NEUTRAL_SFR * (1 + SMILE_INCREASE_PERCENTAGE)
                        IS_CALIBRATED = True
                        gesture_status = "CALIBRATION COMPLETE. Now smile!"
                        color = (0, 255, 0)
                    else:
                        gesture_status = f"Calibrating... ({len(neutral_values)}/{CALIBRATION_FRAMES_REQUIRED})"
                        color = (0, 255, 255)
                else:
                    if current_sfr > NEUTRAL_SFR_THRESHOLD:
                        if SMILE_START_TIME is None:
                            SMILE_START_TIME = time.time()
                        elapsed_time = time.time() - SMILE_START_TIME
                    else:
                        SMILE_START_TIME = None
                        elapsed_time = 0.0

                    if elapsed_time >= SMILE_REQUIRED_DURATION_SECONDS:
                        gesture_status = "VERIFICATION COMPLETE!"
                        color = (0, 255, 0)
                        VERIFIED = True
                    else:
                        remaining = SMILE_REQUIRED_DURATION_SECONDS - elapsed_time
                        gesture_status = f"SMILE! Hold {remaining:.1f}s"
                        color = (0, 255, 255)

                cv2.putText(image, gesture_status, (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        else:
            cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Smile Authentication", image)

        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# ------------------- NEW: SAVE TO EXCEL WHEN VERIFIED ---------------------

if VERIFIED:
    now = datetime.now()
    df = pd.read_excel(EXCEL_FILE)
    df.loc[len(df)] = [user_name, now.strftime("%d-%m-%Y"), now.strftime("%H:%M:%S")]
    df.to_excel(EXCEL_FILE, index=False)

    final_image = np.zeros((200, 600, 3), dtype="uint8")
    cv2.putText(final_image, "Verification Successfully Recorded!", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("SUCCESS", final_image)
    cv2.waitKey(2000)

cap.release()
cv2.destroyAllWindows()