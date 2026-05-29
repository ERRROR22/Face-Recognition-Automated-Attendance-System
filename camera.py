import cv2

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

print("Opened:", cap.isOpened())

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("No frame")
        continue

    cv2.imshow("Camera MSMF", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
