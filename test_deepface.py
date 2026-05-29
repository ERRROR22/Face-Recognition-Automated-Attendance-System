from deepface import DeepFace
import cv2

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    try:
        result = DeepFace.analyze(
            frame,
            actions=['age', 'gender'],
            detector_backend='opencv',  # IMPORTANT
            enforce_detection=False
        )

        print(result)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
