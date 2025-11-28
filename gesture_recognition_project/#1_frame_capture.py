# import cv2
# import mediapipe as mp

# cap=cv2.VideoCapture(0)
# if not cap.isOpened():
#     print("Cannot open camera")
#     exit() 
# while cap.isOpened():
#     success, image =cap.read()
#     if not success:
#         break
#     cv2.imshow("My video capture",image)
#     if cv2.waitKey(100) == ord('q'):
#         break

#     cap.release()
#     cv2.destroyAllWindows()

import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
while cap.isOpened():
    success, image = cap.read()
    if not success:
        break
    cv2.imshow("My video capture",  cv2.flip(image,1))
    if cv2.waitKey(100) == ord('q'):
        break
# end while

cap.release()
cv2.destroyAllWindows()