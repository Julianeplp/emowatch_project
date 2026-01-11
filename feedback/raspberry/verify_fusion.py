import sys
import os
import numpy as np

# Add current dir to path
sys.path.append(os.getcwd())

# Mock config
from unittest.mock import MagicMock
sys.modules["config_loader"] = MagicMock()
mock_config = MagicMock()
mock_config.fusion.audio_weight = 0.2
mock_config.fusion.video_weight = 0.8
sys.modules["config_loader"].config = mock_config

from emotion_fusion import EmotionFusion

def test_fusion():
    fusion = EmotionFusion()
    
    # UNIFIED_EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']
    # AUDIO_LABELS_ORDER = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    # VIDEO_LABELS_ORDER = ['surprised', 'fearful', 'disgust', 'happy', 'sad', 'angry', 'neutral']
    
    # Case 1: Normal Fusion
    print("\n--- TEST 1: Normal Fusion ---")
    # Audio says SAD (index 2 in Unified)
    # Audio Order: neutral, happy, sad, ... -> index 2
    audio_probs = np.zeros(7)
    audio_probs[2] = 1.0 
    
    # Video says HAPPY (index 1 in Unified)
    # Video Order: ..., happy (index 3), ...
    video_probs = np.zeros(7)
    video_probs[3] = 1.0 # Happy slot in VIDEO order
    
    # Result should be mostly Happy (Video weight 0.8)
    res = fusion.fuse(audio_probs, video_probs)
    print(f"Fused: {res['dominant_emotion']} (Conf: {res['confidence']:.2f})")
    print(f"Probs: {res['fused_probs']}")
    
    # Case 2: Silence (Ignore Audio)
    print("\n--- TEST 2: Silence (Ignore Audio) ---")
    # Audio still says SAD (maybe noise/bias)
    
    # Force ignore_audio=True
    res_silent = fusion.fuse(audio_probs, video_probs, ignore_audio=True)
    print(f"Fused (Silent): {res_silent['dominant_emotion']} (Conf: {res_silent['confidence']:.2f})")
    print(f"Probs: {res_silent['fused_probs']}")
    
    # We expect HAPPY (Video 1.0, Audio 0.0)
    expected_happy_idx = 1 # 'happy' in Unified
    if res_silent['dominant_id'] == expected_happy_idx and res_silent['confidence'] > 0.99:
        print("SUCCESS: Audio ignored, Video dominant.")
    else:
        print("FAILURE: Audio was not properly ignored.")

if __name__ == "__main__":
    test_fusion()
