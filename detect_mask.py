from keras.models import load_model
import cv2
import numpy as np

# Load saved model
model = load_model('mask_detector_model.h5')
print("✅ Model loaded successfully!")

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)# cap_dshow will open camra forcely

if not cap.isOpened():
    print("❌ Camera not found!")
    exit()



# Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:#infinity loop to detect each frame
    ret, frame = cap.read() #ret T/F frame is there or not  ,  frame actual image from cmra
    if not ret:
        print("⚠️ Failed to read frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # converting each frame to  grayscale which is faster
    faces = face_cascade.detectMultiScale(gray, 1.3, 5) #detect face with 1.3 zoom and 5 min accuracy
    # face have tuple (x, y, w, h) which define bounding box
    for (x, y, w, h) in faces:
        # Crop face
        face_img = frame[y:y+h, x:x+w]#croping image in each orignal frame
        face_img = cv2.resize(face_img, (224, 224))
        face_img = face_img / 255.0  #converting btwn 0-1
        face_img = np.expand_dims(face_img, axis=0) #batch making

        # Predict
        pred = model.predict(face_img)[0][0]

        if pred > 0.5:
            label = f"Mask ({pred*100:.1f}%)"
            color = (0, 255, 0)
        else:
            label = f"No Mask ({(1-pred)*100:.1f}%)"
            color = (0, 0, 255)

        # Draw box + label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2) #create rectangle around face
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2) # written mask or no mask above rectangle

    # Show output
    cv2.imshow('Mask Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('x'): # exitwith 'x'
        break

cap.release()
cv2.destroyAllWindows()
