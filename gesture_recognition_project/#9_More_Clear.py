import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np
import time

# 1. Initialization of MediaPipe Tools ---
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# 2. Configuration Constants and Global Initialization ---
FACE_NOT_DETECTED_MESSAGE = "NO FACE! Please show your face to continue."

# --- FACE LANDMARKS FOR NORMALIZATION ---
MOUTH_CORNER_INDICES = [291, 61]       # Right mouth corner, Left mouth corner (for Width A)
FACE_SIDE_INDICES = [356, 127]         # Right temple/side, Left temple/side (for Width B)

# --- SMILE DETECTION CONSTANTS (Ratio Based) ---
SMILE_INCREASE_PERCENTAGE = 0.15       # 15% wider mouth = smile
NEUTRAL_SFR_THRESHOLD = 0.0            

# --- TIME-BASED DWELL CONSTANTS ---
SMILE_REQUIRED_DURATION_SECONDS = 2.0  # Must hold smile for 2 seconds
SMILE_START_TIME = 0.0

# --- CALIBRATION STABILITY CONSTANTS ---
CALIBRATION_FRAMES_REQUIRED = 10       # Average 10 frames for stable calibration
neutral_values = []                    # Buffer for calibration frames

# Global states
NEUTRAL_SFR = 0.0
IS_CALIBRATED = False
VERIFIED = False

# --- 3. Distance Calculation Functions ---
def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two points (p1, p2)."""
    return dist.euclidean(p1, p2)

def calculate_sfr(mouth_coords, face_coords):
    """Calculates Smile-to-Face Width Ratio (SFR)."""
    mouth_width = calculate_distance(mouth_coords[0], mouth_coords[1])
    face_width = calculate_distance(face_coords[0], face_coords[1])
    if face_width < 1e-6:
        return 0.0
    return mouth_width / face_width

# --- 4. Video Capture Setup ---
cap = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    recent_sfr = []  # For smoothing SFR readings
    MAX_SAMPLES = 5

    while cap.isOpened():
        if VERIFIED:
            break

        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)
        elapsed_time = 0.0

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mouth_coords, face_coords = [], []
                h, w, _ = image.shape

                # Extract pixel coordinates for mouth and face sides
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

                # --- Calculate & Smooth SFR ---
                current_sfr = calculate_sfr(mouth_coords, face_coords)
                recent_sfr.append(current_sfr)
                if len(recent_sfr) > MAX_SAMPLES:
                    recent_sfr.pop(0)
                current_sfr = np.mean(recent_sfr)

                # --- CALIBRATION LOGIC ---
                if not IS_CALIBRATED:
                    neutral_values.append(current_sfr)
                    if len(neutral_values) >= CALIBRATION_FRAMES_REQUIRED:
                        NEUTRAL_SFR = np.mean(neutral_values)
                        NEUTRAL_SFR_THRESHOLD = NEUTRAL_SFR * (1 + SMILE_INCREASE_PERCENTAGE)
                        IS_CALIBRATED = True
                        gesture_status = "CALIBRATION COMPLETE. Now smile!"
                        color = (0, 255, 0)
                    else:
                        gesture_status = f"Calibrating... ({len(neutral_values)}/{CALIBRATION_FRAMES_REQUIRED})"
                        color = (0, 255, 255)

                # --- SMILE DETECTION AND TIME-BASED DWELL LOGIC ---
                else:
                    if current_sfr > NEUTRAL_SFR_THRESHOLD:
                        if SMILE_START_TIME == 0.0:
                            SMILE_START_TIME = time.time()
                        elapsed_time = time.time() - SMILE_START_TIME
                    else:
                        SMILE_START_TIME = 0.0
                        elapsed_time = 0.0

                    if elapsed_time >= SMILE_REQUIRED_DURATION_SECONDS:
                        gesture_status = "VERIFICATION COMPLETE! Ready for Next Step."
                        color = (0, 255, 0)
                        VERIFIED = True
                    else:
                        time_remaining = SMILE_REQUIRED_DURATION_SECONDS - elapsed_time
                        if elapsed_time > 0:
                            gesture_status = f"SMILE! Hold for {time_remaining:.1f}s"
                            color = (0, 255, 255)
                        else:
                            gesture_status = f"Neutral (Target SFR: >{NEUTRAL_SFR_THRESHOLD:.3f})"
                            color = (255, 165, 0)

                    cv2.putText(image, f"SFR: {current_sfr:.3f} | Target: >{NEUTRAL_SFR_THRESHOLD:.3f}",
                                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(image, gesture_status, (20, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Draw face mesh
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

        else:
            # --- FACE NOT DETECTED: Reset all state variables ---
            cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            IS_CALIBRATED = False
            NEUTRAL_SFR = 0.0
            SMILE_START_TIME = 0.0
            VERIFIED = False
            neutral_values.clear()
            recent_sfr.clear()

        cv2.imshow("My video capture", image)

        # Allow graceful exit
        if cv2.getWindowProperty("My video capture", cv2.WND_PROP_VISIBLE) < 1:
            break
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# --- Cleanup ---
if VERIFIED:
    final_image = np.zeros((200, 600, 3), dtype="uint8")
    cv2.putText(final_image, "Verification Completed Successfully!", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("VERIFICATION SUCCESS", final_image)
    cv2.waitKey(2000)

cap.release()
cv2.destroyAllWindows()
