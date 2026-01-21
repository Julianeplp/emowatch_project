import cv2
import numpy as np
import logging
import queue
import threading
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from typing import Optional
from config_loader import config

logger_level = config.logger.video

logger = logging.getLogger(__name__)
logger.setLevel(logger_level)

class VideoEmotionRecognizer:
    """
    Loads a PyTorch model (EfficientNet) and uses a dedicated thread for inference
    to avoid blocking the main application.
    """
    
    EMOTION_LABELS = ['surprised', 'fearful', 'disgust', 'happy', 'sad', 'angry', 'neutral']
    
    def __init__(self):
        self.dummy_mode = config.emotion_recognition.dummy_mode
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        _model_path = config.emotion_recognition.model_path

        # Transformations for EfficientNet (requires 224x224 input)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        if not self.dummy_mode:
            try:
                logger.info(f"Loading PyTorch model on {self.device}...")
                self.model = self._load_pytorch_model(_model_path)
                logger.info(f"Emotion model loaded successfully from: {_model_path}")
            except Exception as e:
                logger.error(f"Unable to load model from {_model_path}: {e}")
                raise
        else:
            logger.info("DUMMY MODE ACTIVE: AI model not loaded. Simulated emotions will be used.")
             
        try:
            neutral_index = self.EMOTION_LABELS.index("neutral")
        except ValueError: 
            neutral_index = 6
            
        self.last_known_emotion_predictions = np.zeros(7, dtype=np.float32)
        self.last_known_emotion_predictions[neutral_index] = 1
        
        # LifoQueue ensures we always process the most recent face
        self.inference_queue = queue.LifoQueue(maxsize=1) 
        self.inference_thread: Optional[threading.Thread] = None
        self.is_inferring = False

    def _load_pytorch_model(self, path):
        """Rebuilds EfficientNet architecture and loads weights"""
        model = models.efficientnet_b0(weights=None)
        
        # Modify classifier head for 7 emotions
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(num_features, 7)
        )
        
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def _preprocess_image(self, face_roi: np.ndarray):
        """Converts OpenCV image (BGR) to PyTorch tensor"""
        try:
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)
            input_tensor = self.transform(pil_image)
            input_tensor = input_tensor.unsqueeze(0).to(self.device)
            
            return input_tensor
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            return None

    def _inference_loop(self):
        """Main loop running in dedicated inference thread"""
        logger.info("Starting emotion inference thread")
        while self.is_inferring:
            try:
                face_roi = self.inference_queue.get(timeout=1.0)
                
                if face_roi is None:
                    continue

                if not self.dummy_mode:
                    if self.model is None or face_roi.size == 0:
                        self.inference_queue.task_done()
                        continue
                    
                    input_tensor = self._preprocess_image(face_roi)
                    
                    if input_tensor is not None:
                        with torch.no_grad():
                            outputs = self.model(input_tensor)
                            self.last_known_emotion_predictions = torch.softmax(outputs, dim=1).cpu().numpy()[0]                         

                else:
                    # Dummy mode simulates realistic emotion changes every 2-5 seconds
                    import time
                    import random
                    
                    current_time = time.time()
                    
                    if not hasattr(self, 'dummy_next_change_time'):
                        self.dummy_next_change_time = 0
                        self.dummy_current_emotion_idx = self.EMOTION_LABELS.index('neutral')
                    
                    if current_time > self.dummy_next_change_time:
                        if random.random() < 0.3:
                             self.dummy_current_emotion_idx = self.EMOTION_LABELS.index('neutral')
                        else:
                             self.dummy_current_emotion_idx = random.randint(0, len(self.EMOTION_LABELS) - 1)
                        
                        duration = random.uniform(2.0, 5.0)
                        self.dummy_next_change_time = current_time + duration
                        
                    self.last_known_emotion_predictions = np.zeros(7, dtype=np.float32)
                    self.last_known_emotion_predictions[self.dummy_current_emotion_idx] = 1
                    time.sleep(0.05) 
                
                logger.debug(f"Emotion predictions: {self.last_known_emotion_predictions}")
                logger.debug(f"Prediction: {self.get_current_emotion_label()}")
                self.inference_queue.task_done() 

            except queue.Empty:
                pass
            except Exception as e:
                logger.error(f"Error in inference thread: {e}")
        
        logger.info("Stopping emotion inference thread")

    def start_inference_loop(self):
        if self.model is None and not self.dummy_mode:
            logger.warning("Model not loaded and Dummy mode inactive, inference impossible")
            return
        self.is_inferring = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()

    def stop_inference_loop(self):
        self.is_inferring = False
        if self.inference_thread:
            try:
                self.inference_queue.put_nowait(None)
            except queue.Full:
                pass 
            self.inference_thread.join(timeout=2.0)

    def queue_frame_for_analysis(self, face_roi: np.ndarray):
        """
        Adds a face image to the queue (non-blocking).
        Called by FaceDetector after extracting face from camera frame.
        """
        if not self.is_inferring:
            return
            
        try:
            # Clear old item to always process the freshest frame
            self.inference_queue.get_nowait()
        except queue.Empty:
            pass 
        
        try:
            self.inference_queue.put_nowait(face_roi)
        except queue.Full:
            pass

    def get_current_prediction(self) -> np.ndarray:
        return self.last_known_emotion_predictions

    def get_current_emotion_index(self) -> int:
        return self.last_known_emotion_predictions.argmax()

    def get_current_emotion_label(self) -> str:
        return self.EMOTION_LABELS[self.get_current_emotion_index()]