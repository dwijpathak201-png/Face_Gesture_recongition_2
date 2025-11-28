#JSON Packet IS NOT CONSTRUCTED IN IT

import base64
import asyncio
import websockets
import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np
import time
import pandas as pd
from datetime import datetime
import os

# ---------------------- NAME INPUT ------------------------
user_name = input("Enter your name: ")

# ---------------------- EXCEL SETUP ------------------------
EXCEL_FILE = "records.xlsx"

if not os.path.exists(EXCEL_FILE):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_excel(EXCEL_FILE, index=False)

# ---------------------- MEDIAPIPE SETUP ------------------------
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

FACE_NOT_DETECTED_MESSAGE = "NO FACE! Please show your face."

MOUTH_CORNER_INDICES = [291, 61]
FACE_SIDE_INDICES = [356, 127]

SMILE_INCREASE_PERCENTAGE = 0.15
SMILE_REQUIRED_DURATION = 2.0
CALIBRATION_FRAMES_REQUIRED = 10

def calculate_distance(p1, p2):
    return dist.euclidean(p1, p2)

def calculate_sfr(mouth_coords, face_coords):
    mouth_width = calculate_distance(mouth_coords[0], mouth_coords[1])
    face_width = calculate_distance(face_coords[0], face_coords[1])
    if face_width < 1e-6:
        return 0.0
    return mouth_width / face_width

# ---------------------- MEDIAPIPE AUTHENTICATION ------------------------
def perform_authentication():
    cap = cv2.VideoCapture(0)

    neutral_values = []
    recent_sfr = []
    MAX_SAMPLES = 5

    IS_CALIBRATED = False
    VERIFIED = False
    SMILE_START_TIME = None

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while cap.isOpened():

            success, image = cap.read()
            if not success:
                break

            image = cv2.flip(image, 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = image.shape
                    mouth_coords, face_coords = [], []

                    # Mouth & face coordinates
                    for i, indices in enumerate([MOUTH_CORNER_INDICES, FACE_SIDE_INDICES]):
                        for index in indices:
                            lm = face_landmarks.landmark[index]
                            x, y = int(lm.x * w), int(lm.y * h)

                            if i == 0:
                                mouth_coords.append((x, y))
                                cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
                            else:
                                face_coords.append((x, y))
                                cv2.circle(image, (x, y), 3, (255, 0, 0), -1)

                    current_sfr = calculate_sfr(mouth_coords, face_coords)

                    recent_sfr.append(current_sfr)
                    if len(recent_sfr) > MAX_SAMPLES:
                        recent_sfr.pop(0)

                    current_sfr = np.mean(recent_sfr)

                    if not IS_CALIBRATED:
                        neutral_values.append(current_sfr)
                        if len(neutral_values) >= CALIBRATION_FRAMES_REQUIRED:
                            NEUTRAL_SFR = float(np.median(neutral_values))
                            NEUTRAL_THRESHOLD = NEUTRAL_SFR * (1 + SMILE_INCREASE_PERCENTAGE)
                            IS_CALIBRATED = True
                            status = "CALIBRATION COMPLETE → Now smile!"
                            color = (0, 255, 0)
                        else:
                            status = f"Calibrating... ({len(neutral_values)}/{CALIBRATION_FRAMES_REQUIRED})"
                            color = (0, 255, 255)
                    else:
                        if current_sfr > NEUTRAL_THRESHOLD:
                            if SMILE_START_TIME is None:
                                SMILE_START_TIME = time.time()
                            elapsed = time.time() - SMILE_START_TIME
                        else:
                            SMILE_START_TIME = None
                            elapsed = 0.0

                        if elapsed >= SMILE_REQUIRED_DURATION:
                            status = "VERIFICATION COMPLETE!"
                            color = (0, 255, 0)
                            VERIFIED = True
                        else:
                            remaining = SMILE_REQUIRED_DURATION - elapsed
                            status = f"SMILE! Hold {remaining:.1f}s"
                            color = (0, 255, 255)

                    cv2.putText(image, status, (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            else:
                cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Smile Authentication", image)

            if VERIFIED:
                break

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    return VERIFIED

# ---------------------- SAVE TO EXCEL ------------------------
def save_to_excel(name):
    now = datetime.now()
    df = pd.read_excel(EXCEL_FILE)
    df.loc[len(df)] = [name, now.strftime("%d-%m-%Y"), now.strftime("%H:%M:%S")]
    df.to_excel(EXCEL_FILE, index=False)

# ---------------------- WEBSOCKET STREAM ------------------------
async def stream_video(websocket):
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        _, buffer = cv2.imencode('.jpg', frame)
        frame_b64 = base64.b64encode(buffer).decode('utf-8')

        await websocket.send(frame_b64)
        await asyncio.sleep(0.03)

async def websocket_server():
    async with websockets.serve(stream_video, "0.0.0.0", 8000):
        print("WebSocket server running at ws://0.0.0.0:8000")
        await asyncio.Future()

# ---------------------- MAIN PROGRAM ------------------------
if __name__ == "__main__":

    print("Starting Smile Authentication...")
    verified = perform_authentication()

    if verified:
        save_to_excel(user_name)
        print("Verification saved!")

        print("Starting WebSocket video stream...")
        asyncio.run(websocket_server())
