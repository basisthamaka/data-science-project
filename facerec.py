import cv2

# Load cascades
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")
nose_cascade = cv2.CascadeClassifier("haarcascade_mcs_nose.xml")
mouth_cascade = cv2.CascadeClassifier("haarcascade_mcs_mouth.xml")

# Start webcam
cap = cv2.VideoCapture(0)
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces with improved parameters
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=7,
        minSize=(100, 100)  # ignore very small faces
    )

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Define ROI for features
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detect eyes in upper half of the face
        roi_gray_upper = roi_gray[0:h//2, :]
        eyes = eye_cascade.detectMultiScale(
            roi_gray_upper,
            scaleFactor=1.1,
            minNeighbors=10,
            minSize=(30, 30)
        )
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)

        # Detect nose in middle region of face
        roi_gray_middle = roi_gray[h//4:h*3//4, :]
        noses = nose_cascade.detectMultiScale(
            roi_gray_middle,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        for (nx, ny, nw, nh) in noses:
            ny_adjusted = ny + h//4  # adjust y to full ROI
            cv2.rectangle(roi_color, (0 + nx, ny_adjusted), (0 + nx + nw, ny_adjusted + nh), (0, 0, 255), 2)

        # Detect mouth in lower third of the face
        roi_gray_lower = roi_gray[h//2:, :]
        mouths = mouth_cascade.detectMultiScale(
            roi_gray_lower,
            scaleFactor=1.1,
            minNeighbors=15,
            minSize=(40, 40)
        )
        for (mx, my, mw, mh) in mouths:
            my_adjusted = my + h//2  # adjust y to full ROI
            cv2.rectangle(roi_color, (mx, my_adjusted), (mx + mw, my_adjusted + mh), (0, 255, 255), 2)

    cv2.imshow("Accurate Face Feature Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
