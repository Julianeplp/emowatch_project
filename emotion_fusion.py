import numpy as np
import logging
from config_loader import config

logger = logging.getLogger(__name__)
logger_level = config.logger.fusion
logger.setLevel(logger_level)

class EmotionFusion:
    """
    Fuses emotion probabilities from audio and video sources.
    Handles alignment between different emotion label orders.
    """
    # Unified emotion list (our standard order)
    UNIFIED_EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']
    
    # Audio model's emotion order
    AUDIO_LABELS_ORDER = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    
    # Video model's emotion order
    VIDEO_LABELS_ORDER = ['surprised', 'fearful', 'disgust', 'happy', 'sad', 'angry', 'neutral']

    def __init__(self):
        self.audio_weight = config.fusion.audio_weight
        self.video_weight = config.fusion.video_weight
        
        # Normalize weights to sum to 1
        total_weight = self.audio_weight + self.video_weight
        if total_weight > 0:
            self.audio_weight /= total_weight
            self.video_weight /= total_weight
        else:
            logger.warning("Audio and video weights are zero. Using 0.5/0.5 default")
            self.audio_weight = 0.5
            self.video_weight = 0.5
            
        print(f"DEBUG: EmotionFusion Logger Level: {logger.level} (Effective: {logger.getEffectiveLevel()})")
        logger.info(f"EmotionFusion initialized with Audio={self.audio_weight:.2f}, Video={self.video_weight:.2f}")

    def fuse(self, audio_probs: np.ndarray, video_probs: np.ndarray, ignore_audio: bool = False) -> dict:
        """
        Fuses audio and video probability vectors.
        
        Args:
            audio_probs: Audio probabilities (order: AUDIO_LABELS_ORDER)
            video_probs: Video probabilities (order: VIDEO_LABELS_ORDER)
            ignore_audio: If True, forces audio weight to 0 (used when silent)
            
        Returns:
            Dictionary with:
            - 'fused_probs': Fused probabilities (order: UNIFIED_EMOTIONS)
            - 'dominant_id': Index of dominant emotion
            - 'dominant_emotion': Label of dominant emotion
            - 'confidence': Score of dominant emotion
        """
        
        # Check if sources are valid
        audio_valid = audio_probs is not None and len(audio_probs) == len(self.AUDIO_LABELS_ORDER)
        video_valid = video_probs is not None and len(video_probs) == len(self.VIDEO_LABELS_ORDER)
        
        if not audio_valid and not video_valid:
            # Return neutral as default
            default_probs = np.zeros(len(self.UNIFIED_EMOTIONS))
            default_probs[0] = 1.0  # neutral
            return {
                'fused_probs': default_probs,
                'dominant_id': 0,
                'dominant_emotion': 'neutral',
                'confidence': 1.0
            }
            
        # Align video probabilities to unified order
        aligned_video_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        if video_valid:
            for i, label in enumerate(self.VIDEO_LABELS_ORDER):
                unified_index = self.UNIFIED_EMOTIONS.index(label)
                aligned_video_probs[unified_index] = video_probs[i]

        # Align audio probabilities to unified order
        aligned_audio_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        if audio_valid:
            for i, label in enumerate(self.AUDIO_LABELS_ORDER):
                unified_index = self.UNIFIED_EMOTIONS.index(label)
                aligned_audio_probs[unified_index] = audio_probs[i]
        
        # Calculate fusion
        final_probs = np.zeros(len(self.UNIFIED_EMOTIONS), dtype=np.float32)
        
        # Determine effective weights for this iteration
        current_audio_weight = self.audio_weight
        current_video_weight = self.video_weight
        neutral_bias = 0.0
        
        if ignore_audio:
            current_audio_weight = 0.0
            # When silent, don't trust video 100%, add neutral bias
            current_video_weight = 0.7 
            neutral_bias = 0.3
            
            if not video_valid:
                # If no video and we're supposed to ignore audio, we're stuck
                # Just return neutral in this case
                if audio_valid:
                    pass 
        
        if audio_valid and video_valid:
             final_probs = (aligned_audio_probs * current_audio_weight) + (aligned_video_probs * current_video_weight)
        elif audio_valid:
            if ignore_audio:
                # Silent with only audio available, return neutral
                final_probs[0] = 1.0
            else:
                final_probs = aligned_audio_probs
        elif video_valid:
            if ignore_audio:
                # Apply reduced weight on video to leave room for neutral bias
                final_probs = aligned_video_probs * current_video_weight
            else:
                final_probs = aligned_video_probs
        
        # Apply neutral bias
        if neutral_bias > 0:
            final_probs[0] += neutral_bias
            
        # Normalize to ensure sum equals 1
        if np.sum(final_probs) > 0:
            final_probs /= np.sum(final_probs)
            
        dominant_idx = np.argmax(final_probs)

        logger.debug(f"Fusion probs: {final_probs}")
        logger.debug(f"Emotion: {self.UNIFIED_EMOTIONS[dominant_idx]}\n")
        
        return {
            'fused_probs': final_probs,
            'dominant_id': dominant_idx,
            'dominant_emotion': self.UNIFIED_EMOTIONS[dominant_idx],
            'confidence': float(final_probs[dominant_idx])
        }