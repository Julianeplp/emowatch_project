from flask import Flask, render_template, Response
import logging
import cv2
import time
import threading

# On importe le *type* du manager, pas l'instance
from ble_manager import SmartwatchBLEManager

logger = logging.getLogger(__name__)

def generate_video_frames(manager: SmartwatchBLEManager):
    """Générateur pour le flux vidéo."""
    while True:
        time.sleep(0.033) # ~30 images/seconde
        
        frame_to_send = None
        # On accède au FaceDetector *via* le manager
        face_detector = manager.face_detector
        
        with face_detector.frame_lock:
            if face_detector.output_frame is None:
                continue
            
            frame_to_send = face_detector.output_frame.copy()
            faces = face_detector.last_detected_faces
            
            # On accède à l'EmotionRecognizer *via* le manager
            emotion_label = manager.emotion_recognizer.get_current_emotion_label()
        
        # --- Dessiner sur l'image ---
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(frame_to_send, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame_to_send, 
                    emotion_label, 
                    (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, (0, 255, 0), 2
                )
        
        # --- Encoder en JPEG ---
        (flag, encoded_image) = cv2.imencode(".jpg", frame_to_send)
        if not flag:
            continue
        
        # --- Envoyer l'image au format multipart ---
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encoded_image) + b'\r\n')

def create_app(manager_instance: SmartwatchBLEManager):
    """Crée l'application Flask et définit les routes."""
    app = Flask(__name__)
    
    # Désactiver le logging verbeux de Flask
    log_flask = logging.getLogger('werkzeug')
    log_flask.setLevel(logging.ERROR)
    
    @app.route('/')
    def index():
        """Route pour la page d'accueil."""
        return render_template('index.html')

    @app.route('/video_feed')
    def video_feed():
        """Route pour le flux vidéo."""
        return Response(
            generate_video_frames(manager_instance),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    
    return app

def start_web_server(manager_instance: SmartwatchBLEManager):
    """Lance le serveur Flask dans un thread séparé."""
    app = create_app(manager_instance)
    logger.info("Démarrage du serveur web sur http://0.0.0.0:5000")
    # Note: host='0.0.0.0' le rend accessible sur votre réseau local
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)