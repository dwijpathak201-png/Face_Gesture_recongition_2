import cv2
import mediapipe as mp

mp_darwing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
 )as face_mesh: 

    if not cap.isOpened():
        print("Cannot open camera")
        exit()
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        result= face_mesh.process(image)
        for face_landmarks in result.multi_face_landmarks:
            mp_darwing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections =mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles
                .get_default_face_mesh_tesselation_style()
            )
        
        cv2.imshow("My video capture",  cv2.flip(image,1))
        if cv2.waitKey(100) == ord('q'):
            break
    

    cap.release()
    cv2.destroyAllWindows()