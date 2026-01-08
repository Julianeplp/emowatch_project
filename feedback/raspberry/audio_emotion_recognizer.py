import logging
import numpy as np
import threading
import queue
import time
from typing import Optional

logger = logging.getLogger(__name__)

class AudioEmotionRecognizer:
    """
    Reconnaissance d'émotion basée sur l'audio.
    Pour l'instant, c'est un placeholder/dummy.
    """
    
    EMOTION_LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        # TODO: Charger un vrai modèle (ex: TensorFlow Lite, PyTorch, ou autre)
        logger.info("AudioEmotionRecognizer initialisé (Mode Dummy pour l'instant)")
        
        self.last_emotion_index = 0
        self.last_emotion_label = "neutral"

    def predict_emotion(self, audio_block: np.ndarray) -> tuple[int, str]:
        """
        Prend un bloc audio (numpy array float32) et retourne (index, label).
        """
        if audio_block is None or audio_block.size == 0:
            return 0, "neutral"
            
        # --- DUMMY LOGIC ---
        # Ici on simule une détection basée sur l'énergie du signal (volume)
        # Juste pour avoir quelque chose qui bouge un peu
        
        rms = np.sqrt(np.mean(audio_block**2))
        
        # Si c'est très calme -> neutral ou calm
        if rms < 0.01:
            idx = 1 # calm
        # Si c'est fort -> angry ou surprised
        elif rms > 0.2:
            idx = 4 # angry
        else:
            # Aléatoire stable pour le reste
            # On utilise le hash du rms pour que ce soit déterministe sur le même block
            import random
            random.seed(int(rms * 10000)) 
            idx = random.choice([0, 2, 3, 5, 6, 7])
            
        self.last_emotion_index = idx
        self.last_emotion_label = self.EMOTION_LABELS[idx]
        
        return self.last_emotion_index, self.last_emotion_label
