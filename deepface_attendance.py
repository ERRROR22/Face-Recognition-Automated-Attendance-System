from deepface import DeepFace
import cv2
import os
import time

video = cv2.VideoCapture(0)
marked_today = set()

while True:
    ret, frame = video.read()
    if not ret:
        break

    try:
        # Detect faces first
        faces = DeepFace.extract_faces(
            img_path=frame,
            enforce_detection=False
        )

        # 🔴 RULE 1: Only if ONE face detected
        if len(faces) == 1:

            results = DeepFace.find(
                img_path=frame,
                db_path="dataset",
                model_name="Facenet512",
                enforce_detection=False
            )

            if len(results) > 0 and not results[0].empty:

                best_match = results[0].iloc[0]
                identity = best_match['identity']
                distance = best_match['distance']

                accuracy = max(0, (1 - distance)) * 100
                name = os.path.basename(os.path.dirname(identity))

                print(f"{name} - Accuracy: {accuracy:.2f}%")

                # 🔴 RULE 2: 85% threshold
                if accuracy >= 85:

                    if name not in marked_today:

                        print(f"✅ PRESENT MARKED: {name}")
                        marked_today.add(name)

                    cv2.putText(frame,
                                f"{name} ({accuracy:.1f}%)",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2)
                else:
                    cv2.putText(frame,
                                "LOW ACCURACY",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 0, 255),
                                2)

        else:
            # If no face OR multiple faces
            cv2.putText(frame,
                        "ONLY ONE PERSON ALLOWED",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

    except:
        pass

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
