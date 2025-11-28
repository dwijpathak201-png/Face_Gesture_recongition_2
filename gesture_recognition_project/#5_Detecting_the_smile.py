# The system calculates a geometric metric based on the landmarks:
# Mouth Aspect Ratio (MAR): Used to detect expressions like a smile.
# for smile gesture: use of baseline concept or netural width, with global variables

import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np

# 1. Same MediaPipe Tools ---
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# 2. Configuration Constants ---
FACE_NOT_DETECTED_MESSAGE = "NO FACE! Please show your face to continue."

# Global declarations
global NEUTRAL_WIDTH, IS_CALIBRATED, MIN_SMILE_WIDTH_THRESHOLD

# --- NEW SMILE CONSTANTS & CALIBRATION VARIABLES ---
SMILE_INCREASE_PERCENTAGE = 0.15 # Must be 15% (0.15) wider than neutral to count as a smile

# Global variables for calibration state
NEUTRAL_WIDTH = 0.0
IS_CALIBRATED = False
MIN_SMILE_WIDTH_THRESHOLD = 0.0
        
# Indices for inner mouth landmarks (only need the corners for width)
MOUTH_LANDMARKS = [291, 61, 13, 14] 

# 3. Distance Calculation Functions ---
def calculate_distance(p1, p2):
    """Calculates the Euclidean distance between two points (p1, p2)."""
    return dist.euclidean(p1, p2)

# The MAR/Smile Ratio function is no longer needed, as we use absolute distance.

# --- 4. Video Capture Setup ---
cap = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh: 

    # Access global variables before any assignment
    
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
        
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1) 

        # Convert image to RGB for MediaPipe (Good practice)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)
        
        # --- 5. CORE LOGIC: FACE PRESENCE CHECK ---
        if results.multi_face_landmarks:
            
            for face_landmarks in results.multi_face_landmarks:
                
                # --- LANDMARK EXTRACTION ---
                mouth_points_pixel = []
                h, w, c = image.shape
                
                # 1. Extract and convert the 4 key pixel coordinates
                # Only need the first two (corners) for the horizontal distance
                corner_indices = MOUTH_LANDMARKS[0:2] # [291, 61]
                
                for i in corner_indices:
                    lm = face_landmarks.landmark[i]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    mouth_points_pixel.append((x, y))
                    
                    # Draw the key mouth points for visualization
                    cv2.circle(image, (x, y), 3, (0, 255, 255), -1) 

                # --- SMILE DETECTION LOGIC ---
                
                # Current mouth width (distance between P1 and P2)
                current_width = calculate_distance(mouth_points_pixel[0], mouth_points_pixel[1])
                
                if not IS_CALIBRATED:
                    # 2. CALIBRATION: Store the neutral width on the first stable frame
                    NEUTRAL_WIDTH = current_width
                    # Calculate the required width for a smile (15% increase)
                    MIN_SMILE_WIDTH_THRESHOLD = NEUTRAL_WIDTH * (1 + SMILE_INCREASE_PERCENTAGE)
                    IS_CALIBRATED = True
                    gesture_status = f"CALIBRATING... Neutral: {NEUTRAL_WIDTH:.2f}"
                    color = (0, 255, 255) # Yellow/Cyan
                
                else:
                    # 3. CHECK: See if the current width exceeds the smile threshold
                    if current_width > MIN_SMILE_WIDTH_THRESHOLD:
                        gesture_status = "TRUE SMILE DETECTED! (Liveness Success)"
                        color = (0, 255, 0) # Green
                    else:
                        gesture_status = f"Neutral (Target Width >{MIN_SMILE_WIDTH_THRESHOLD:.2f})"
                        color = (255, 165, 0) # Orange/Cyan

                    # Display the current width for tracking
                    cv2.putText(image, f"Current Width: {current_width:.2f}", (20, 80), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(image, gesture_status, (20, 110), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # 4. Draw the Face Mesh Tessellation
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles
                    .get_default_face_mesh_tesselation_style()
                )
        
        else:
            # --- FACE NOT DETECTED: Display message and reset calibration ---
            cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Reset calibration if the face disappears
            IS_CALIBRATED = False
            NEUTRAL_WIDTH = 0.0

        # Display the result and handle exit key
        cv2.imshow("My video capture", image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'): 
            break
    
# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()