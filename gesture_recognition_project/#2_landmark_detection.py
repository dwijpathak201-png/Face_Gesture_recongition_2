import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)
mp_face_mesh = mp.solutions.face_mesh

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
 )as face_mesh: 
   
    #with [expression] as [variable/specific name on which we want to specify the expression]
    #iska specific use kiya hai face mesh ka process ma marking ka liya instead of drawing

    if not cap.isOpened():
        print("Cannot open camera")
        exit()
    while cap.isOpened():
        success, image = cap.read()

        result= face_mesh.process(image)
        for face_landmarks in result.multi_face_landmarks:
            print(face_landmarks)
            
        if not success:
            break
        cv2.imshow("My video capture",  cv2.flip(image,1))
        if cv2.waitKey(100) == ord('q'):
            break
    

    cap.release()
    cv2.destroyAllWindows()