import cv2
import threading
import logging
import time
from typing import Optional
import numpy as np
from config_loader import config
from video_server import VideoServer

logger = logging.getLogger(__name__)

class FaceDetector:
    """Détecteur de visage pour activer/désactiver le mode conversation"""
    
    def __init__(self):
        self.detection_time = config.face_detection.detection_time
        self.absence_time = config.face_detection.absence_time
        self.camera_index = config.face_detection.camera_index
        self.debug_mode = (config.logger.video == "DEBUG")
        
        # Charger le classificateur Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.video_server: Optional[VideoServer] = None
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        
        # Callbacks
        self.on_conversation_start = None
        self.on_conversation_end = None
        self.on_face_found = None
        
        # État de détection
        self.face_detected = False
        self.face_first_detected_time: Optional[float] = None
        self.face_last_seen_time: Optional[float] = None
        self.in_conversation = False
        
        # Stockage thread-safe pour le flux web
        self.frame_lock = threading.Lock()
        self.output_frame: Optional[np.ndarray] = None
        self.last_detected_faces: list = []
    
    def set_callbacks(self, on_start=None, on_end=None, on_face_found=None):
        self.on_conversation_start = on_start
        self.on_conversation_end = on_end
        self.on_face_found = on_face_found
    
    def start(self):
        if self.is_running:
            logger.warning("La détection est déjà en cours")
            return

        # Flux video depuis le DAQ
        if self.camera_index < 0:
            logger.info("Utilisation du flux vidéo réseau (VideoServer)")
            self.video_server = VideoServer()
            self.video_server.start()
        else:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Impossible d'ouvrir la caméra {self.camera_index}")
                return
            # OPTIMISATION RPI: Réduire la résolution pour garantir la fluidité
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        
        self.is_running = True
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        logger.info("Détection de visage démarrée")
    
    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0) # TODO: pourquoi 2s ?
        if self.cap:
            self.cap.release()
        if self.video_server:
            self.video_server.stop()
        cv2.destroyAllWindows()
        logger.info("Détection de visage arrêtée")
    
    def _detection_loop(self):
        while self.is_running:
            if self.camera_index < 0:
                if self.video_server:
                    frame = self.video_server.get_latest_frame()
                else:
                    frame = None
                
                if frame is None:
                    time.sleep(0.05) # Attendre un peu si pas de frame
                    continue
            else:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Impossible de lire l'image de la caméra")
                    time.sleep(0.1)
                    continue
            
            frame_for_detection = frame.copy()
            gray = cv2.cvtColor(frame_for_detection, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            with self.frame_lock:
                self.output_frame = frame_for_detection
                self.last_detected_faces = faces

            # --- Debug Display ---
            if self.debug_mode:
                debug_frame = frame_for_detection.copy()
                for (x, y, w, h) in faces:
                    cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.imshow("Debug Face Detector", debug_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            # ---------------------

            current_time = time.time()
            
            if len(faces) > 0:
                self.face_last_seen_time = current_time
                
                if self.on_face_found:
                    try:
                        self.on_face_found(frame_for_detection, faces) 
                    except Exception as e:
                        logger.error(f"Erreur dans callback on_face_found: {e}")
                
                if not self.face_detected:
                    self.face_detected = True
                    self.face_first_detected_time = current_time
                    logger.info("Visage détecté")
                
                if self.face_first_detected_time:
                    detection_duration = current_time - self.face_first_detected_time
                    if detection_duration >= self.detection_time and not self.in_conversation:
                        self.in_conversation = True
                        logger.info(f"Mode conversation activé")
                        if self.on_conversation_start:
                            try: self.on_conversation_start()
                            except Exception as e: logger.error(f"Erreur callback: {e}")
            
            else:
                if self.face_detected:
                    if self.face_last_seen_time:
                        absence_duration = current_time - self.face_last_seen_time
                        if absence_duration >= self.absence_time and self.in_conversation:
                            self.in_conversation = False
                            logger.info(f"Mode conversation désactivé")
                            if self.on_conversation_end:
                                try: self.on_conversation_end()
                                except Exception as e: logger.error(f"Erreur callback: {e}")
                            self.face_detected = False
                            self.face_first_detected_time = None
            
            time.sleep(0.1)