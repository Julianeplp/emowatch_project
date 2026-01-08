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

logger = logging.getLogger(__name__)

class EmotionRecognizer:
    """
    Charge un modèle PyTorch (EfficientNet) et utilise un thread dédié pour l'inférence
    afin de ne pas bloquer l'application principale.
    """
    
    # Ordre spécifique au modèle PyTorch fourni
    EMOTION_LABELS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'anger', 'neutral']
    
    def __init__(self, model_path: str = None, dummy_mode: bool = None):
        self.dummy_mode = dummy_mode if dummy_mode is not None else config.emotion_recognition.dummy_mode
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Chemin par défaut ou configuration
        _model_path = model_path if model_path else getattr(config.emotion_recognition, 'model_path', "model/best_efficientnet_rafdb_ravdess1.pth")

        # Définition des transformations (taille 224x224 requise pour EfficientNet)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        if not self.dummy_mode:
            try:
                logger.info(f"Chargement du modèle PyTorch sur {self.device}...")
                self.model = self._load_pytorch_model(_model_path)
                logger.info(f"Modèle d'émotion chargé avec succès depuis: {_model_path}")
            except Exception as e:
                logger.error(f"Impossible de charger le modèle depuis {_model_path}: {e}")
                # En cas d'échec critique, on peut soit lever l'erreur, soit passer en dummy
                # Ici on lève l'erreur pour signaler le problème de config
                raise
        else:
            logger.info("MODE DUMMY ACTIVE: Le modèle IA ne sera pas chargé. Des émotions simulées seront utilisées.")
             
        try:
            neutral_index = self.EMOTION_LABELS.index("neutral")
        except ValueError: neutral_index = 6
            
        self.last_known_emotion_index: int = neutral_index
        
        # LifoQueue garantit que nous traitons toujours le visage le plus récent
        self.inference_queue = queue.LifoQueue(maxsize=1) 
        self.inference_thread: Optional[threading.Thread] = None
        self.is_inferring = False

    def _load_pytorch_model(self, path):
        """
        Reconstruit l'architecture EfficientNet et charge les poids.
        """
        # Charge l'architecture de base sans les poids ImageNet
        model = models.efficientnet_b0(weights=None)
        
        # Modifie la couche de classification pour correspondre aux 7 émotions
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(num_features, 7)
        )
        
        # Charge les poids (state_dict)
        # map_location assure que ça marche même si on passe de GPU à CPU
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval() # Mode évaluation (fige le dropout, batchnorm, etc.)
        return model

    def _preprocess_image(self, face_roi: np.ndarray):
        """
        Convertit l'image OpenCV (BGR/Numpy) en Tensor PyTorch prêt pour l'inférence.
        """
        try:
            # 1. Conversion BGR (OpenCV) -> RGB
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            
            # 2. Conversion en objet PIL Image
            pil_image = Image.fromarray(face_rgb)
            
            # 3. Application des transformations (Resize, Normalize, ToTensor)
            input_tensor = self.transform(pil_image)
            
            # 4. Ajout de la dimension batch (1, C, H, W) et envoi sur le device (CPU/GPU)
            input_tensor = input_tensor.unsqueeze(0).to(self.device)
            
            return input_tensor
        except Exception as e:
            logger.error(f"Erreur de préprocessing: {e}")
            return None

    def _inference_loop(self):
        """La boucle qui tourne dans le thread dédié."""
        logger.info("Démarrage du thread d'inférence d'émotion.")
        while self.is_inferring:
            try:
                # Attend (bloquant) qu'un item soit dans la queue
                face_roi = self.inference_queue.get(timeout=1.0)
                
                if face_roi is None: # "Poison pill" pour arrêter
                    continue

                if not self.dummy_mode:
                    if self.model is None or face_roi.size == 0:
                        self.inference_queue.task_done()
                        continue
                    
                    # --- Début de l'inférence PyTorch ---
                    input_tensor = self._preprocess_image(face_roi)
                    
                    if input_tensor is not None:
                        with torch.no_grad(): # Désactive le calcul des gradients pour aller plus vite
                            outputs = self.model(input_tensor)
                            # On récupère l'index de la plus grande probabilité
                            prediction = torch.argmax(outputs, dim=1)
                            emotion_index = int(prediction.item())
                    else:
                        emotion_index = self.last_known_emotion_index
                    # --- Fin de l'inférence ---
                else:
                    # --- Mode Dummy "Intelligent" ---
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
                        
                    emotion_index = self.dummy_current_emotion_idx
                    time.sleep(0.05) 
                    # ------------------

                # Mise à jour de l'état
                if emotion_index != self.last_known_emotion_index:
                    if 0 <= emotion_index < len(self.EMOTION_LABELS):
                        self.last_known_emotion_index = emotion_index
                        # Optionnel : logger moins souvent ou seulement sur changement majeur
                        # logger.debug(f"Emotion detectée: {self.EMOTION_LABELS[emotion_index]}")
                    else:
                        logger.warning(f"Index d'émotion prédit ({emotion_index}) hors limites.")
                
                self.inference_queue.task_done() 

            except queue.Empty:
                pass
            except Exception as e:
                logger.error(f"Erreur dans le thread d'inférence: {e}")
        
        logger.info("Arrêt du thread d'inférence d'émotion.")

    def start_inference_loop(self):
        """Démarre le thread d'inférence."""
        if self.model is None and not self.dummy_mode:
            logger.warning("Modèle non chargé et mode Dummy inactif, inférence impossible.")
            return
        self.is_inferring = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()

    def stop_inference_loop(self):
        """Arrête le thread d'inférence."""
        self.is_inferring = False
        if self.inference_thread:
            try:
                self.inference_queue.put_nowait(None)
            except queue.Full:
                pass 
            self.inference_thread.join(timeout=2.0)

    def queue_frame_for_analysis(self, face_roi: np.ndarray):
        """
        Ajoute l'image d'un visage à la file d'attente (non-bloquant).
        Cette méthode est appelée par le FaceDetector qui a extrait le visage de la frame caméra.
        """
        if not self.is_inferring:
            return
            
        try:
            # Efface l'ancien item pour toujours traiter le plus frais
            self.inference_queue.get_nowait()
        except queue.Empty:
            pass 
        
        try:
            self.inference_queue.put_nowait(face_roi)
        except queue.Full:
            pass

    def get_current_emotion_index(self) -> int:
        return self.last_known_emotion_index

    def get_current_emotion_label(self) -> str:
        if 0 <= self.last_known_emotion_index < len(self.EMOTION_LABELS):
            return self.EMOTION_LABELS[self.last_known_emotion_index]
        return "unknown"