import cv2
from emotion_utils import load_emotion_model, detect_emotion, display_result


def main():
    """Main function that runs the emotion detection program"""
    
    # Initialization
    processor, model = load_emotion_model()
    face_cascade = cv2.CascadeClassifier('cascades/haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    # Main loop
    while True:
        # Capture frame from webcam
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces (convert to grayscale first)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract and resize face region
            face_roi = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (224, 224))
            
            # Predict emotion and display result
            emotion, confidence = detect_emotion(face_resized, processor, model)
            display_result(frame, x, y, w, h, emotion, confidence)
        
        # Display face count
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Emotion Detection', frame)
        
        # Exit on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()