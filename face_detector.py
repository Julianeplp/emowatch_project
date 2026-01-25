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
    """Detects faces to trigger conversation mode on/off"""
    
    def __init__(self):
        self.detection_time = config.face_detection.detection_time
        self.absence_time = config.face_detection.absence_time
        self.camera_index = config.face_detection.camera_index
        self.debug_mode = (config.logger.video == "DEBUG")
        
        # Load Haar Cascade classifier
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
        
        # Detection state
        self.face_detected = False
        self.face_first_detected_time: Optional[float] = None
        self.face_last_seen_time: Optional[float] = None
        self.in_conversation = False
        
        # Thread-safe storage for web streaming
        self.frame_lock = threading.Lock()
        self.output_frame: Optional[np.ndarray] = None
        self.last_detected_faces: list = []
    
    def set_callbacks(self, on_start=None, on_end=None, on_face_found=None):
        self.on_conversation_start = on_start
        self.on_conversation_end = on_end
        self.on_face_found = on_face_found
    
    def start(self):
        if self.is_running:
            logger.warning("Detection already running")
            return

        # Use network video stream or local camera
        if self.camera_index < 0:
            logger.info("Using network video stream (VideoServer)")
            self.video_server = VideoServer()
            self.video_server.start()
        else:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                logger.error(f"Cannot open camera {self.camera_index}")
                return
            # Lower resolution for better performance on RPi
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        
        self.is_running = True
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        logger.info("Face detection started")
    
    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        if self.video_server:
            self.video_server.stop()
        cv2.destroyAllWindows()
        logger.info("Face detection stopped")
    
    def _detection_loop(self):
        while self.is_running:
            if self.camera_index < 0:
                if self.video_server:
                    frame = self.video_server.get_latest_frame()
                else:
                    frame = None
                
                if frame is None:
                    time.sleep(0.05)
                    continue
            else:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Cannot read camera frame")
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

            # Debug window to visualize detections
            if self.debug_mode:
                try:
                    debug_frame = frame_for_detection.copy()
                    for (x, y, w, h) in faces:
                        cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.imshow("Debug Face Detector", debug_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except cv2.error:
                    # Likely running in headless mode or no X11
                    pass
                except Exception as e:
                    logger.warning(f"Debug display error: {e}")

            current_time = time.time()
            
            if len(faces) > 0:
                self.face_last_seen_time = current_time
                
                if self.on_face_found:
                    try:
                        self.on_face_found(frame_for_detection, faces) 
                    except Exception as e:
                        logger.error(f"Error in on_face_found callback: {e}")
                
                if not self.face_detected:
                    self.face_detected = True
                    self.face_first_detected_time = current_time
                    logger.info("Face detected")
                
                # Check if face present long enough to start conversation
                if self.face_first_detected_time:
                    detection_duration = current_time - self.face_first_detected_time
                    if detection_duration >= self.detection_time and not self.in_conversation:
                        self.in_conversation = True
                        logger.info(f"Conversation mode activated")
                        if self.on_conversation_start:
                            try: 
                                self.on_conversation_start()
                            except Exception as e: 
                                logger.error(f"Callback error: {e}")
            
            else:
                # Check if face absent long enough to end conversation
                if self.face_detected:
                    if self.face_last_seen_time:
                        absence_duration = current_time - self.face_last_seen_time
                        if absence_duration >= self.absence_time and self.in_conversation:
                            self.in_conversation = False
                            logger.info(f"Conversation mode deactivated")
                            if self.on_conversation_end:
                                try: 
                                    self.on_conversation_end()
                                except Exception as e: 
                                    logger.error(f"Callback error: {e}")
                            self.face_detected = False
                            self.face_first_detected_time = None
            
            time.sleep(0.1)