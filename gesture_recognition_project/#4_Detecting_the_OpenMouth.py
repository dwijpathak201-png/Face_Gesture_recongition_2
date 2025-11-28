# The system calculates a geometric metric based on the landmarks:
# Mouth Aspect Ratio (MAR): Used to detect expressions like an open mouth or a smile.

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
MAR_THRESHOLD = 0.50
 
 # Threshold for open mouth        /smile detection still to figure out
 # Indices for inner mouth landmarks used for MAR/Mouth aspect ratio calculation

MOUTH_LANDMARKS = [291, 61, 13, 14] 

# 3. Distance Calculation Functions ---
def calculate_distance(p1, p2):
    """Calculates the Euclidean distance between two points (p1, p2)."""
    return dist.euclidean(p1, p2)

def calculate_mar(mouth_coords):
    """Calculates the Mouth Aspect Ratio (MAR)."""
    # mouth_coords: [LeftCorner, RightCorner, InnerTop, InnerBottom]
    p1, p2, p3, p4 = mouth_coords 
    
    # Vertical distance: Inner Top Lip (P3) to Inner Bottom Lip (P4)
    A = calculate_distance(p3, p4) 
    
    # Horizontal distance: Left Corner (P1) to Right Corner (P2)
    B = calculate_distance(p1, p2)
    
    # MAR = Vertical / Horizontal
    mar = A / B
    return mar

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
        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image,1) 

        # Convert image to RGB for MediaPipe (Good practice)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)
        
        # --- 5. CORE LOGIC: FACE PRESENCE CHECK (CRASH PREVENTION) ---
        if results.multi_face_landmarks:
            
            # --- FACE DETECTED: Draw mesh and analyze gesture ---
            
            for face_landmarks in results.multi_face_landmarks:
                
                # --- MAR CALCULATION ---
                mouth_points_pixel = []
                h, w, c = image.shape
                
                # 1. Extract and convert the 4 key pixel coordinates
                for i in MOUTH_LANDMARKS:
                    lm = face_landmarks.landmark[i]
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    mouth_points_pixel.append((x, y))
                    
                    # Draw the key mouth points for visualization
                    cv2.circle(image, (x, y), 3, (0, 255, 255), -1) 

                current_mar = calculate_mar(mouth_points_pixel)
                
                # 2. Decision Logic: Check for smile/open mouth
                if current_mar > MAR_THRESHOLD:
                    # Instant detection (no temporal filter/dwell time)
                    gesture_status = "SMILING/MOUTH OPEN!"
                    color = (0, 255, 0) # Green
                else:
                    gesture_status = "Face Neutral"
                    color = (255, 165, 0) # Orange/Cyan

                # 3. Display Status and MAR value
                cv2.putText(image, f"MAR: {current_mar:.2f}", (20, 80), 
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
            # --- FACE NOT DETECTED: Display message but continue loop ---
            cv2.putText(image, FACE_NOT_DETECTED_MESSAGE, (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            # The program will now continue to loop, waiting for a face to reappear.

        # Display the result and handle exit key
        cv2.imshow("My video capture", image)
        
        # Reduced waitKey delay for smoother video
        if cv2.waitKey(5) & 0xFF == ord('q'): 
            break
    
# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()