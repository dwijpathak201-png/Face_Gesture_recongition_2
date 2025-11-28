# usage of variable for smile counter for ensuring the completion
# worked on verfication dialogue box as well

import cv2
import mediapipe as mp
from scipy.spatial import distance as dist
import numpy as np

# 1. Initialization of MediaPipe Tools ---
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh

# 2. Configuration Constants and Global Initialization ---
FACE_NOT_DETECTED_MESSAGE = "NO FACE! Please show your face to continue."

# Global declarations
global NEUTRAL_WIDTH, IS_CALIBRATED, MIN_SMILE_WIDTH_THRESHOLD

# --- SMILE DETECTION CONSTANTS ---
SMILE_INCREASE_PERCENTAGE = 0.15 # Must be 15% (0.15) wider than neutral to count as a smile
MIN_SMILE_WIDTH_THRESHOLD = 0.0 

# --- SMILE DWELL TIME CONSTANTS ---
SMILE_FRAMES_REQUIRED = 5    
SMILE_COUNTER = 0           

# --- NEW: VERIFICATION STATE FLAG ---
VERIFIED = False            # Becomes True upon successful liveness check

# Global variables initialized to their starting state
NEUTRAL_WIDTH = 0.0
IS_CALIBRATED = False 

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
        
        # --- NEW: CHECK IF VERIFICATION IS COMPLETE ---
        if VERIFIED:
            # If successfully verified, break the loop immediately
            break
            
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
                
                # 1. Extract and convert the 2 key corner pixel coordinates
                corner_indices = [291, 61] 
                
                for i in corner_indices:
                    lm = face_landmarks.landmark[i]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    mouth_points_pixel.append((x, y))
                    
                    # Draw the key mouth points for visualization
                    cv2.circle(image, (x, y), 3, (0, 255, 255), -1) 

                # Current mouth width (distance between left corner and right corner)
                current_width = calculate_distance(mouth_points_pixel[0], mouth_points_pixel[1])
                
                # --- CALIBRATION LOGIC ---
                if not IS_CALIBRATED:
                    NEUTRAL_WIDTH = current_width
                    MIN_SMILE_WIDTH_THRESHOLD = NEUTRAL_WIDTH * (1 + SMILE_INCREASE_PERCENTAGE)
                    IS_CALIBRATED = True
                    gesture_status = f"CALIBRATING... Neutral Width: {NEUTRAL_WIDTH:.2f}"
                    color = (0, 255, 255) # Yellow/Cyan
                    
                # --- SMILE DETECTION AND STABILIZATION LOGIC ---
                else:
                    # 3. CHECK SMILE IN THIS FRAME: Update the Smile Counter
                    if current_width > MIN_SMILE_WIDTH_THRESHOLD:
                        SMILE_COUNTER += 1
                    else:
                        SMILE_COUNTER = 0

                    # 4. FINAL STATUS CHECK: Determine the display status
                    if SMILE_COUNTER >= SMILE_FRAMES_REQUIRED:
                        gesture_status = "VERIFICATION COMPLETE! Ready for Next Step."
                        color = (0, 255, 0) # Green
                        VERIFIED = True # SET THE SUCCESS FLAG
                    else:
                        gesture_status = f"Neutral (Hold Smile for {SMILE_FRAMES_REQUIRED - SMILE_COUNTER} frames)"
                        color = (255, 165, 0) # Orange/Cyan

                    # Display the current width and target width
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
            SMILE_COUNTER = 0
            
        # Display the result and handle exit key
        cv2.imshow("My video capture", image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'): 
            break
    
# --- Cleanup: Run AFTER the loop breaks (either by 'q' or successful verification) ---

# Display Final Success Message (Optional: Keep window open briefly after success)
if VERIFIED:
    # Create a simple success window
    final_image = np.zeros((200, 600, 3), dtype="uint8")
    cv2.putText(final_image, "Verification Completed Successfully!", (20, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("VERIFICATION SUCCESS", final_image)
    cv2.waitKey(2000) # Keep success message visible for 2 seconds

cap.release()
cv2.destroyAllWindows()