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

from wav2vec_model import EmotionClassifier

logger_level = config.logger.audio
logger = logging.getLogger(__name__)
logger.setLevel(logger_level)

DEVICE = torch.device("cpu")
WAV2VEC_MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
USER_MODEL_PATH = config.audio.user_model_path

class AudioEmotionRecognizer:
    """
    Audio-based emotion recognition using Wav2Vec2.
    Processes 3-second audio blocks to predict emotions.
    """
    
    EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    def __init__(self):
        logger.info("Initializing AudioEmotionRecognizer (Wav2Vec)...")
        
        # Load Wav2Vec2 Processor & Extractor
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

            # Optimize for Raspberry Pi with dynamic quantization
            logger.info("Optimizing Wav2Vec model for CPU (Quantization)...")
            self.extractor = torch.quantization.quantize_dynamic(
                self.extractor, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.extractor.eval()
        except Exception as e:
            logger.error(f"Error loading Wav2Vec: {e}")
            raise e

        # Load custom emotion classifier
        try:
            # input_dim=1024 because large model outputs 1024 features
            # Classifier doubles this internally (Mean + Max pooling) to 2048
            self.model = EmotionClassifier(input_dim=1024, num_classes=len(self.EMOTION_LABELS)).to(DEVICE)
            
            checkpoint = torch.load(USER_MODEL_PATH, map_location=DEVICE, weights_only=True)
            self.model.load_state_dict(checkpoint)
            self.model.eval()
            logger.info(f"Model loaded from {USER_MODEL_PATH}")
            
        except Exception as e:
            logger.error(f"Error loading classifier: {e}")
            raise e

        # Initialize with neutral (100%)
        self.last_probs = np.zeros(len(self.EMOTION_LABELS), dtype=np.float32)
        self.last_probs[0] = 1.0
        
        self.audio_input: Optional[AudioInput] = None
        self.is_inferring = False
        self.inference_thread: Optional[threading.Thread] = None
        self.is_silent = True
        
    def set_audio_input(self, audio_input: AudioInput):
        self.audio_input = audio_input

    def start_inference_loop(self):
        if self.is_inferring:
            return
        
        if self.audio_input is None:
            logger.error("Cannot start audio inference: AudioInput not defined")
            return

        self.is_inferring = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()
        logger.info("Audio inference thread started")

    def stop_inference_loop(self):
        self.is_inferring = False
        if self.inference_thread:
            self.inference_thread.join(timeout=2.0)
        logger.info("Audio inference thread stopped")

    def _inference_loop(self):
        while self.is_inferring:
            try:
                # Get audio block (ideally 3 seconds for Wav2Vec)
                audio_block = self.audio_input.get_audio_block()
                
                self.predict_emotion(audio_block)
                
                # Sleep between predictions (Wav2Vec is heavy on Pi)
                time.sleep(1.0)
                
            except Exception as e:
                logger.error(f"Error in audio inference loop: {e}")
                time.sleep(1.0)

    def predict_emotion(self, audio_block: np.ndarray) -> np.ndarray:
        """
        Takes audio block (numpy float32 array) and returns 
        probability array for each emotion.
        """
        if audio_block is None or audio_block.size == 0:
            self.is_silent = True
            return self.last_probs

        # Basic volume check for silence detection
        max_vol = np.max(np.abs(audio_block))
        if max_vol < 0.02:  # Lower threshold since Wav2Vec is robust
            self.is_silent = True
            return self.last_probs
        
        self.is_silent = False

        # Wav2Vec handles volume variations well, just check for NaN/Inf
        if np.isnan(audio_block).any():
            return self.last_probs

        try:
            # Wav2Vec processing (expects float32 at 16kHz)
            inputs = self.processor(audio_block, sampling_rate=16000, return_tensors="pt", padding=True)
            
            with torch.no_grad():
                outputs = self.extractor(**inputs)
            
            # Pooling strategy: Mean + Max (matches training)
            hidden_states = outputs.last_hidden_state  # (Batch, Time, 1024)
            
            mean_pool = torch.mean(hidden_states, dim=1).squeeze()
            max_pool, _ = torch.max(hidden_states, dim=1)
            max_pool = max_pool.squeeze()
            
            # Concatenate to (2048,)
            features = torch.cat((mean_pool, max_pool), dim=0).unsqueeze(0)

            # Classifier inference
            with torch.no_grad():
                prediction = self.model(features)
                probs = torch.softmax(prediction, dim=1).cpu().numpy()[0]
                
            self.last_probs = probs
            
        except Exception as e:
            logger.error(f"Error during Wav2Vec prediction: {e}")

        return self.last_probs

    def get_current_prediction(self) -> np.ndarray:
        return self.last_probs
    
    def get_is_silent(self) -> bool:
        return self.is_silent

    def get_current_emotion_index(self) -> int:
        return self.last_probs.argmax()

    def get_current_emotion_label(self) -> str:
        return self.EMOTION_LABELS[self.get_current_emotion_index()]