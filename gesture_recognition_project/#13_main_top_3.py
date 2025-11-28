import base64
import asyncio
import websockets
import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np
import time
import json

# ---- Mediapipe Setup ----
mp_face_mesh = mp.solutions.face_mesh

MOUTH = [291, 61]
FACE = [356, 127]

def dist_calc(p1, p2):
    return dist.euclidean(p1, p2)

def get_sfr(mouth, face):
    w1 = dist_calc(mouth[0], mouth[1])
    w2 = dist_calc(face[0], face[1])
    return w1 / w2 if w2 != 0 else 0


async def stream(websocket):

    cap = cv2.VideoCapture(0)

    smile_start = None
    calibrated = False
    neutral_vals = []
    THRESH = 0
    CALIB_FRAMES = 10
    SMILE_HOLD = 2.0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True
    ) as mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            img = cv2.flip(frame, 1)
            h, w, _ = img.shape

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            sfr = 0
            status = "Calibrating..."
            timer = 0

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0]

                m = []
                f = []

                for idx in MOUTH:
                    p = lm.landmark[idx]
                    m.append((int(p.x * w), int(p.y * h)))

                for idx in FACE:
                    p = lm.landmark[idx]
                    f.append((int(p.x * w), int(p.y * h)))

                sfr = get_sfr(m, f)

                # ---- Calibration ----
                if not calibrated:
                    neutral_vals.append(sfr)
                    if len(neutral_vals) >= CALIB_FRAMES:
                        neutral = np.median(neutral_vals)
                        THRESH = neutral * 1.15
                        calibrated = True
                        status = "Calibration complete. Smile!"
                    else:
                        status = f"Calibrating {len(neutral_vals)}/{CALIB_FRAMES}"

                # ---- Smile Detection ----
                else:
                    if sfr > THRESH:
                        if smile_start is None:
                            smile_start = time.time()
                        timer = time.time() - smile_start

                        if timer >= SMILE_HOLD:
                            status = "VERIFIED ✔"
                        else:
                            status = f"Hold smile: {SMILE_HOLD - timer:.1f}s"

                    else:
                        smile_start = None
                        timer = 0
                        status = "Smile to verify"

            # ---- Encode Frame ----
            _, buffer = cv2.imencode('.jpg', img)
            frame_b64 = base64.b64encode(buffer).decode('utf-8')

            # ---- JSON Packet ----
            packet = {
                "frame": frame_b64,
                "sfr": round(sfr, 3),
                "status": status,
                "timer": round(timer, 2)
            }

            await websocket.send(json.dumps(packet))
            await asyncio.sleep(0.03)


async def main():
    print("WebSocket running on ws://localhost:8000")
    async with websockets.serve(stream, "0.0.0.0", 8000):
        await asyncio.Future()

asyncio.run(main())
