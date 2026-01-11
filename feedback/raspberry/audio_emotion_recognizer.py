import logging
import numpy as np
import threading
import queue
import time
from typing import Optional
from audio_input import AudioInput
import torch  # Added
import torch.nn as nn  # Added
from tools.extract_audio import extract_features  # Added: Ensure this file is in your path
from config_loader import config

logger_level = config.logger.audio
logger = logging.getLogger(__name__)
logger.setLevel(logger_level)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SELayer(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.se = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.se(x)
        return x * w

class ResidualBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.dropout(out)
        return self.norm(x + out)

class EmotionMLP_Best(nn.Module):
    def __init__(self, input_dim, num_classes=7, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.res_blocks = nn.Sequential(
            ResidualBlock(1024, 2048, dropout=dropout),
            ResidualBlock(1024, 2048, dropout=dropout),
            ResidualBlock(1024, 2048, dropout=dropout)
        )
        self.se = SELayer(1024, reduction=16)
        self.head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.proj(x)
        x = self.res_blocks(x)
        x = self.se(x)
        x = self.head(x)
        return x


class AudioEmotionRecognizer:
    """
    Reconnaissance d'émotion basée sur l'audio.
    """
    
    EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    def __init__(self):
        self.model_path = config.audio.model_path
        self.mean = np.load(config.audio.mean_path)
        self.std = np.load(config.audio.std_path)

        self.model = EmotionMLP_Best(input_dim=106, num_classes=len(self.EMOTION_LABELS)).to(DEVICE)
        self.model.load_state_dict(torch.load(self.model_path, map_location=DEVICE))
        self.model.eval()

        logger.info("AudioEmotionRecognizer initialisé")
        #
        # Initialisation par défaut (Probabilité de 100% sur 'neutral' à l'index 0)
        self.last_probs = np.zeros(len(self.EMOTION_LABELS), dtype=np.float32)
        self.last_probs[0] = 1.0
        
        self.audio_input: Optional[AudioInput] = None
        self.is_inferring = False
        self.inference_thread: Optional[threading.Thread] = None
        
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
                # On récupère le bloc audio (peut être bloquant ou non selon implém)
                # Ici get_audio_block renvoie le buffer courant
                audio_block = self.audio_input.get_audio_block()
                
                # On lance la prédiction
                self.predict_emotion(audio_block)
                
                # On dort un peu pour ne pas spammer le CPU (ex: 2 prédictions / sec)
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Erreur dans la boucle d'inférence audio: {e}")
                time.sleep(1.0)

    def predict_emotion(self, audio_block: np.ndarray) -> np.ndarray:
        """
        Prend un bloc audio (numpy array float32) et retourne un tableau 
        de probabilités pour chaque émotion.
        """
        if audio_block is None or audio_block.size == 0:
            return self.last_probs

        # 1. Normalization with noise floor
        
        #max_vol = np.max(np.abs(audio_block))
        
        # Consider it silence if below threshold
        #if max_vol < 0.05: 
        #    return self.last_probs

        # Normalize, but don't amplify noise indefinitely. 
        # If max_vol is 0.05, we scale by 1/0.1 = 10x, not 20x.
        # If max_vol is 0.5, we scale by 1/0.5 = 2x.
        # This "soft clamp" keeps noise quiet.
        #scale_factor = 1.0 / max(max_vol, 0.1) 
        #pass # placeholder for readability
        
        #audio_chunk = audio_block * scale_factor
        #audio_chunk = np.append(audio_chunk[0], audio_chunk[1:] - 0.97 * audio_chunk[:-1])

        # 2. Feature Extraction
        try:
            features = extract_features(audio_chunk, sr=16000)
            
            # 3. Standardization (Z-score)
            
            #features = (features - self.mean) / (self.std + 1e-6)
            
            # 4. Inference
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = self.model(x)
                # On récupère le vecteur de probabilités via softmax
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                
            self.last_probs = probs
            
        except Exception as e:
            logger.error(f"Erreur lors de la prédiction : {e}")

        logger.debug(f"Prédictions de l'émotion: {self.last_probs}")
        logger.debug(f"Prédiction: {self.get_current_emotion_label()}")

        return self.last_probs

    def get_current_prediction(self) -> np.ndarray:
        return self.last_probs

    def get_current_emotion_index(self) -> int:
        return self.last_probs.argmax()

    def get_current_emotion_label(self) -> str:
        return self.EMOTION_LABELS[self.get_current_emotion_index()]
