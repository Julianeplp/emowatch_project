import numpy as np
import argparse
import cv2

"""
Needed to be executed : 
model 
face detection
"""

class App():
    def __init__(self, model):
        self.model = model
        pass

    def run(self):
        cv2.namedWindow('Video', cv2.WINDOW_NORMAL)

        # dictionary which assigns each label an emotion (alphabetical order)
        emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}
        # start the webcam feed
        face_cascade = cv2.CascadeClassifier("./data/opencv/haarcascade_frontalface_default.xml")
        profile_cascade = cv2.CascadeClassifier("./data/opencv/haarcascade_profileface.xml")
        cap = cv2.VideoCapture(0)

        while True:
            # Find haar cascade to draw bounding box around face
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces (improve is needed)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            if len(faces) == 0:
                faces = profile_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y-50), (x+w, y+h+10), (255, 0, 0), 2)
                roi_gray = gray[y:y + h, x:x + w]
                cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
                # Get the prediction from the model from the cropped image
                prediction = self.model.predict(cropped_img)
                # maxindex = int(np.argmax(prediction))
                maxindex = prediction
                cv2.putText(frame, emotion_dict[maxindex], (x+20, y-60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
            cv2.imshow('Video', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
        cap.release()
        cv2.destroyAllWindows()