import cv2 as cv2
import sys

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  

if not cap.isOpened():
    print("❌ Could not open webcam. Exiting...")
    cap.release()
    cv2.destroyAllWindows()
    exit()   # <- stops script immediately

while True:
    ret, frame = cap.read()
    cv2.imshow("WebCam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # press q to quit
     break
cap.release()
cv2.destroyAllWindows()

