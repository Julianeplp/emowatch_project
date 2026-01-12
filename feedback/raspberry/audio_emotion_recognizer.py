import logging
import numpy as np
import threading
import queue
import time
from typing import Optional
from audio_input import AudioInput
import torch
import torch.nn as nn
from config_loader import config
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# Import the new model definition
from wav2vec_model import EmotionClassifier

logger_level = config.logger.audio
logger = logging.getLogger(__name__)
logger.setLevel(logger_level)

DEVICE = torch.device("cpu")
WAV2VEC_MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
USER_MODEL_PATH = "model/best_emotion_model.pth"

class AudioEmotionRecognizer:
    """
    Reconnaissance d'émotion basée sur l'audio (Wav2Vec2).
    """
    
    EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    def __init__(self):
        logger.info("Initialisation de AudioEmotionRecognizer (Wav2Vec)...")
        
        # 1. Load Wav2Vec2 Processor & Extractor
        try:
            LOCAL_WAV2VEC_PATH = "models/wav2vec2_emotion"

            self.processor = Wav2Vec2Processor.from_pretrained(
                LOCAL_WAV2VEC_PATH, 
                local_files_only=True
            )

            self.extractor = Wav2Vec2Model.from_pretrained(
                LOCAL_WAV2VEC_PATH, 
                local_files_only=True
            )

            # Optimization for Raspberry Pi (Dynamic Quantization)
            logger.info("Optimisation du modèle Wav2Vec pour CPU (Quantization)...")
            self.extractor = torch.quantization.quantize_dynamic(
                self.extractor, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.extractor.eval()
        except Exception as e:
            logger.error(f"Erreur lors du chargement de Wav2Vec: {e}")
            raise e

        # 2. Load Emotion Classifier
        try:
            # Note: input_dim=1024 because the large model outputs 1024 features
            # The classifier doubles this internally (Mean + Max pooling) -> 2048
            self.model = EmotionClassifier(input_dim=1024, num_classes=len(self.EMOTION_LABELS)).to(DEVICE)
            
            # Load weights
            # map_location is important if training was on GPU
            checkpoint = torch.load(USER_MODEL_PATH, map_location=DEVICE, weights_only=True)
            self.model.load_state_dict(checkpoint)
            self.model.eval()
            logger.info(f"Modèle chargé depuis {USER_MODEL_PATH}")
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement du classifier: {e}")
            raise e

        # Initialisation par défaut (Neutral 100%)
        self.last_probs = np.zeros(len(self.EMOTION_LABELS), dtype=np.float32)
        self.last_probs[0] = 1.0
        
        self.audio_input: Optional[AudioInput] = None
        self.is_inferring = False
        self.inference_thread: Optional[threading.Thread] = None
        self.is_silent = True # Default to silence
        
    def set_audio_input(self, audio_input: AudioInput):
        self.audio_input = audio_input

    def start_inference_loop(self):
        if self.is_inferring:
            return
        
        if self.audio_input is None:
            logger.error("Impossible de démarrer l'inférence audio: AudioInput non défini")
            return

        self.is_inferring = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()
        logger.info("Démarrage du thread d'inférence audio.")

    def stop_inference_loop(self):
        self.is_inferring = False
        if self.inference_thread:
            self.inference_thread.join(timeout=2.0)
        logger.info("Arrêt du thread d'inférence audio.")

    def _inference_loop(self):
        while self.is_inferring:
            try:
                # On récupère le bloc audio (3 secondes idéalement pour Wav2Vec)
                audio_block = self.audio_input.get_audio_block()
                
                # On lance la prédiction
                self.predict_emotion(audio_block)
                
                # On dort un peu (Wav2Vec est lourd, donc peut-être qu'on ne peut pas faire 2fps sur Pi)
                # On vise 1.5 - 2s de pause ?
                time.sleep(1.0)
                
            except Exception as e:
                logger.error(f"Erreur dans la boucle d'inférence audio: {e}")
                time.sleep(1.0)

    def predict_emotion(self, audio_block: np.ndarray) -> np.ndarray:
        """
        Prend un bloc audio (numpy array float32) et retourne un tableau 
        de probabilités pour chaque émotion.
        """
        if audio_block is None or audio_block.size == 0:
            self.is_silent = True
            return self.last_probs

        # 1. Basic Volume Check (Silence Detection)
        max_vol = np.max(np.abs(audio_block))
        if max_vol < 0.02: # Seuil un peu plus bas car Wav2Vec est robuste
            self.is_silent = True
            return self.last_probs
        
        self.is_silent = False

        # Pas besoin de normalisation complexe "1/max", Wav2Vec gère bien les variations
        # Cependant, s'assurer qu'on n'a pas de Nan/Inf
        if np.isnan(audio_block).any():
            return self.last_probs

        try:
            # 2. Wav2Vec Processing
            # processor attend un array float32 (ce qu'on a déjà)
            # sampling_rate=16000 est CRITIQUE. Nos buffers doivent être à 16k.
            inputs = self.processor(audio_block, sampling_rate=16000, return_tensors="pt", padding=True)
            
            with torch.no_grad():
                # Extractor forward
                outputs = self.extractor(**inputs)
            
            # 3. Pooling (Mean + Max) match 'inference.py' logic
            hidden_states = outputs.last_hidden_state # (Batch, Time, 1024)
            
            mean_pool = torch.mean(hidden_states, dim=1).squeeze()
            max_pool, _ = torch.max(hidden_states, dim=1)
            max_pool = max_pool.squeeze() # (Batch, 1024) -> (1024,) if batch=1
            
            # Concatenate -> (2048,)
            features = torch.cat((mean_pool, max_pool), dim=0).unsqueeze(0) # (1, 2048)

            # 4. Classifier Inference
            with torch.no_grad():
                prediction = self.model(features)
                probs = torch.softmax(prediction, dim=1).cpu().numpy()[0]
                
            self.last_probs = probs
            
        except Exception as e:
            logger.error(f"Erreur lors de la prédiction Wav2Vec: {e}")

        #logger.debug(f"Prédictions: {self.last_probs}")
        #logger.debug(f"Label: {self.get_current_emotion_label()}")

        return self.last_probs

    def get_current_prediction(self) -> np.ndarray:
        return self.last_probs
    
    def get_is_silent(self) -> bool:
        return self.is_silent

    def get_current_emotion_index(self) -> int:
        return self.last_probs.argmax()

    def get_current_emotion_label(self) -> str:
        return self.EMOTION_LABELS[self.get_current_emotion_index()]
