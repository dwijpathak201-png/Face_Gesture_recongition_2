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

# Global declarations
global NEUTRAL_WIDTH, IS_CALIBRATED, MIN_SMILE_WIDTH_THRESHOLD

# --- SMILE DETECTION CONSTANTS ---
SMILE_INCREASE_PERCENTAGE = 0.15 # Must be 15% wider than neutral to count as a smile
MIN_SMILE_WIDTH_THRESHOLD = 0.0 

# --- TIME-BASED DWELL CONSTANTS ---
SMILE_REQUIRED_DURATION_SECONDS = 2.0# <-- 3-SECOND HOLD TIME
SMILE_START_TIME = 0.0               # Tracks the timestamp when the smile started

# Global variables initialized to their starting state
NEUTRAL_WIDTH = 0.0
IS_CALIBRATED = False 
VERIFIED = False            # Becomes True upon successful liveness check

# Indices for inner mouth landmarks 
MOUTH_LANDMARKS = [291, 61, 13, 14] 

# 3. Distance Calculation Functions ---
def calculate_distance(p1, p2):
    """Calculates the Euclidean distance between two points (p1, p2)."""
    return dist.euclidean(p1, p2)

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
        
    while cap.isOpened():
        
        # --- CHECK AND BREAK LOOP ON SUCCESS ---
        if VERIFIED:
            break
            
        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1) 

        # Convert image to RGB for MediaPipe (Good practice)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)
        
        elapsed_time = 0.0 # Initialize elapsed time for display
        
        # --- 5. CORE LOGIC: FACE PRESENCE CHECK ---
        if results.multi_face_landmarks:
            
            for face_landmarks in results.multi_face_landmarks:
                
                # --- LANDMARK EXTRACTION ---
                mouth_points_pixel = []
                h, w, c = image.shape
                
                # 1. Extract and convert the 2 key corner pixel coordinates
                corner_indices = [291, 61] 
                
                for i in corner_indices:
                    lm = face_landmarks.landmark[i]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    mouth_points_pixel.append((x, y))
                    
                    cv2.circle(image, (x, y), 3, (0, 255, 255), -1) 

                current_width = calculate_distance(mouth_points_pixel[0], mouth_points_pixel[1])
                
                # --- CALIBRATION LOGIC ---
                if not IS_CALIBRATED:
                    NEUTRAL_WIDTH = current_width
                    MIN_SMILE_WIDTH_THRESHOLD = NEUTRAL_WIDTH * (1 + SMILE_INCREASE_PERCENTAGE)
                    IS_CALIBRATED = True
                    gesture_status = f"CALIBRATING... Neutral Width: {NEUTRAL_WIDTH:.2f}"
                    color = (0, 255, 255) # Yellow/Cyan
                    
                # --- SMILE DETECTION AND TIME-BASED DWELL LOGIC ---
                else:
                    # 3. CHECK SMILE IN THIS FRAME: Start/Continue the timer
                    if current_width > MIN_SMILE_WIDTH_THRESHOLD:
                        
                        if SMILE_START_TIME == 0.0:
                            # Start the timer on the first frame of the sustained smile
                            SMILE_START_TIME = time.time()
                        
                        # Calculate the elapsed time
                        elapsed_time = time.time() - SMILE_START_TIME
                        
                    else:
                        # Not smiling (or below threshold), reset the timer
                        SMILE_START_TIME = 0.0
                        elapsed_time = 0.0 

                    # 4. FINAL STATUS CHECK: Determine the display status
                    if elapsed_time >= SMILE_REQUIRED_DURATION_SECONDS:
                        gesture_status = "VERIFICATION COMPLETE! Ready for Next Step."
                        color = (0, 255, 0) # Green
                        VERIFIED = True # SET THE SUCCESS FLAG
                    else:
                        # Calculate time remaining for display
                        time_remaining = SMILE_REQUIRED_DURATION_SECONDS - elapsed_time
                        
                        # Display the countdown if the timer is running
                        if elapsed_time > 0:
                            gesture_status = f"SMILE! Hold for {time_remaining:.1f}s"
                            color = (0, 255, 255) # Yellow while smiling
                        else:
                            gesture_status = f"Neutral (Target: >{MIN_SMILE_WIDTH_THRESHOLD:.2f})"
                            color = (255, 165, 0) # Orange/Cyan

                    # Display the current width and status
                    cv2.putText(image, f"Width: {current_width:.2f} | Target: >{MIN_SMILE_WIDTH_THRESHOLD:.2f}", (20, 80), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(image, gesture_status, (20, 110), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # 5. Draw the Face Mesh Tessellation
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_tesselation_style()
                )
        
        else:
            # --- FACE NOT DETECTED: Reset all state variables ---
            cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            IS_CALIBRATED = False
            NEUTRAL_WIDTH = 0.0
            SMILE_START_TIME = 0.0 # Reset timer on face loss
            
        # Display the result and handle exit key
        cv2.imshow("My video capture", image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'): 
            break
    
# --- Cleanup: Run AFTER the loop breaks ---

# Display Final Success Message (Optional)
if VERIFIED:
    final_image = np.zeros((200, 600, 3), dtype="uint8")
    cv2.putText(final_image, "Verification Completed Successfully!", (20, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("VERIFICATION SUCCESS", final_image)
    cv2.waitKey(2000) # Keep visible for 2 seconds

cap.release()
cv2.destroyAllWindows()


# Movement of person from frame is creaing a gesture recongition problem
