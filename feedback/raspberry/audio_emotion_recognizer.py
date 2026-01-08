import logging
import numpy as np
import threading
import queue
import time
from typing import Optional
import torch  # Added
import torch.nn as nn  # Added
from tools.extract_audio import extract_features  # Added: Ensure this file is in your path

logger = logging.getLogger(__name__)

MODEL_PATH = "audio_model.pth"
MEAN_PATH = "audio_scaler_mean.npy"
STD_PATH = "audio_scaler_std.npy"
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
    
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.mean = np.load(MEAN_PATH)
        self.std = np.load(STD_PATH)

        self.model = EmotionMLP_Best(input_dim=106, num_classes=len(self.EMOTION_LABELS)).to(DEVICE)
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        self.model.eval()

        logger.info("AudioEmotionRecognizer initialisé")
        
        # Initialisation par défaut (Probabilité de 100% sur 'neutral' à l'index 0)
        self.last_probs = np.zeros(len(self.EMOTION_LABELS), dtype=np.float32)
        self.last_probs[0] = 1.0

    def predict_emotion(self, audio_block: np.ndarray) -> np.ndarray:
        """
        Prend un bloc audio (numpy array float32) et retourne un tableau 
        de probabilités pour chaque émotion.
        """
        if audio_block is None or audio_block.size == 0:
            return self.last_probs

        # 1. Normalization & Pre-emphasis
        max_vol = np.max(np.abs(audio_block))
        if max_vol < 0.01: # Silence threshold
            # En cas de silence, on retourne les dernières probas connues ou neutre
            return self.last_probs

        audio_chunk = audio_block / (max_vol + 1e-7)
        audio_chunk = np.append(audio_chunk[0], audio_chunk[1:] - 0.97 * audio_chunk[:-1])

        # 2. Feature Extraction
        try:
            features = extract_features(audio_chunk, sr=16000)
            
            # 3. Standardization (Z-score)
            features = (features - self.mean) / (self.std + 1e-6)
            
            # 4. Inference
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = self.model(x)
                # On récupère le vecteur de probabilités via softmax
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                
            self.last_probs = probs
            
        except Exception as e:
            logger.error(f"Erreur lors de la prédiction : {e}")

        return self.last_probs
