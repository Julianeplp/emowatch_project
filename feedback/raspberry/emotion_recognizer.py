import cv2
import numpy as np
import tensorflow as tf
import logging
import queue
import threading
from typing import Optional
from config_loader import config

logger = logging.getLogger(__name__)

class EmotionRecognizer:
    """
    Charge un modèle TensorFlow et utilise un thread dédié pour l'inférence
    afin de ne pas bloquer l'application principale.
    """
    
    EMOTION_LABELS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'angry', 'neutral']
    INPUT_SHAPE = (100, 100)
    
    def __init__(self, model_path: str = None, dummy_mode: bool = None):
        self.dummy_mode = dummy_mode if dummy_mode is not None else config.emotion_recognition.dummy_mode
        self.model = None
        
        _model_path = model_path if model_path else config.emotion_recognition.model_path

        if not self.dummy_mode:
            try:
                self.model = tf.keras.models.load_model(_model_path)
                logger.info(f"Modèle d'émotion chargé depuis: {_model_path}")
                logger.info(f"Forme d'entrée attendue: (None, {self.INPUT_SHAPE[0]}, {self.INPUT_SHAPE[1]}, 3)")
            except Exception as e:
                logger.error(f"Impossible de charger le modèle depuis {_model_path}: {e}")
                raise
        else:
            logger.info("MODE DUMMY ACTIVE: Le modèle IA ne sera pas chargé. Des émotions simulées seront utilisées.")
             
        try:
            neutral_index = self.EMOTION_LABELS.index("neutral") # Neutral est toujours le 0
        except ValueError: neutral_index = 0
            
        self.last_known_emotion_index: int = neutral_index
        
        # LifoQueue (Last-In, First-Out) avec maxsize=1
        # Garantit que nous traitons toujours le cadre le plus récent
        self.inference_queue = queue.LifoQueue(maxsize=1) 
        self.inference_thread: Optional[threading.Thread] = None
        self.is_inferring = False

    def _preprocess_image(self, face_roi: np.ndarray) -> np.ndarray:
        face_resized = cv2.resize(face_roi, self.INPUT_SHAPE)
        face_normalized = face_resized.astype('float32') / 255.0
        face_final = np.expand_dims(face_normalized, axis=0)
        return face_final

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
                        continue
                    
                    # --- Début de l'inférence (coûteux) ---
                    processed_face = self._preprocess_image(face_roi)
                    prediction = self.model.predict(processed_face)
                    emotion_index = int(np.argmax(prediction[0]))
                    # --- Fin de l'inférence ---
                else:
                    # --- Mode Dummy "Intelligent" ---
                    import time
                    import random
                    
                    current_time = time.time()
                    
                    # Initialisation des variables d'état dummy si elles n'existent pas
                    if not hasattr(self, 'dummy_next_change_time'):
                        self.dummy_next_change_time = 0
                        self.dummy_current_emotion_idx = 0 # Neutral
                    
                    # Si le temps est écoulé, on change d'émotion
                    if current_time > self.dummy_next_change_time:
                        # On choisit une nouvelle émotion aléatoire
                        # On favorise "neutre" (0) ou une émotion active
                        if random.random() < 0.3:
                             # 30% de chance de revenir à neutre
                             self.dummy_current_emotion_idx = 0
                        else:
                             # Sinon n'importe quelle autre
                             self.dummy_current_emotion_idx = random.randint(0, len(self.EMOTION_LABELS) - 1)
                        
                        # On définit la durée de cette émotion (entre 2 et 5 secondes)
                        duration = random.uniform(2.0, 5.0)
                        self.dummy_next_change_time = current_time + duration
                        
                    emotion_index = self.dummy_current_emotion_idx
                    time.sleep(0.05) # Simulation temps calcul
                    # ------------------

                if emotion_index != self.last_known_emotion_index:
                    if emotion_index < len(self.EMOTION_LABELS):
                        self.last_known_emotion_index = emotion_index
                        logger.info(f"Nouvelle émotion prédite: {self.EMOTION_LABELS[emotion_index]}")
                    else:
                        logger.warning(f"Index d'émotion prédit ({emotion_index}) hors limites.")
                
                self.inference_queue.task_done() # Signale que la tâche est finie

            except queue.Empty:
                # Timeout, la queue est vide, on continue la boucle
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
            # Envoie un "None" pour débloquer le .get() s'il attend
            try:
                self.inference_queue.put_nowait(None)
            except queue.Full:
                pass # Le thread est déjà en train de s'arrêter
            self.inference_thread.join(timeout=2.0)

    # TODO: Comprendre cette fonction
    def queue_frame_for_analysis(self, face_roi: np.ndarray):
        """
        Ajoute un frame à la file d'attente (non-bloquant).
        Appelé depuis le thread FaceDetector.
        """
        if not self.is_inferring:
            return
            
        try:
            # Efface l'ancien item (non-bloquant)
            self.inference_queue.get_nowait()
        except queue.Empty:
            pass # C'est normal, la queue était vide
        
        try:
            # Ajoute le nouvel item (non-bloquant)
            self.inference_queue.put_nowait(face_roi)
        except queue.Full:
            pass # C'est normal, une autre frame vient juste d'arriver

    def get_current_emotion_index(self) -> int:
        return self.last_known_emotion_index

    def get_current_emotion_label(self) -> str:
        return self.EMOTION_LABELS[self.last_known_emotion_index]