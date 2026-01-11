import sys
import os
import numpy as np
import logging

# Add current dir to sys.path to ensure imports work
sys.path.append(os.getcwd())

# --- MOCKING MISSING LIBRARIES ---
from unittest.mock import MagicMock
sys.modules["soundfile"] = MagicMock()
sys.modules["python_speech_features"] = MagicMock()

# Mock tools.extract_audio.extract_features to return dummy features
mock_extract = MagicMock()
# Return random features: shape (106,)
def dummy_extract_features(y, sr=16000):
    return np.random.rand(106).astype(np.float32)

mock_extract.extract_features = dummy_extract_features
sys.modules["tools"] = MagicMock()
sys.modules["tools.extract_audio"] = mock_extract

try:
    from audio_emotion_recognizer import AudioEmotionRecognizer
    # Patch the imported function just in case
    import audio_emotion_recognizer
    audio_emotion_recognizer.extract_features = dummy_extract_features
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def test_prediction():
    print("Initializing Recognizer...")
    try:
        recognizer = AudioEmotionRecognizer()
    except Exception as e:
        print(f"Failed to initialize: {e}")
        # If config fails, we can't test easily without mocking, but let's see.
        return

    print("\n--- Testing silence ---")
    silence = np.zeros(16000, dtype=np.float32)
    # The fix should make this return the *last* probability (initialized to Neutral 100%)
    # because max_vol < 0.05
    probs_silence = recognizer.predict_emotion(silence)
    print(f"Silence Probs: {probs_silence}")
    print(f"Silence Prediction: {recognizer.get_current_emotion_label()}")

    print("\n--- Testing random noise (simulating loud audio) ---")
    # Simulate some audio with volume > 0.05
    # Uniform between -0.2 and 0.2 has max abs 0.2 > 0.05
    noise = np.random.uniform(-0.2, 0.2, 8000).astype(np.float32) 
    # Note: 8000 samples might be too short for some features but let's try 
    # Or match typical chunk size if known. The code uses whatever it gets.
    
    probs_noise = recognizer.predict_emotion(noise)
    print(f"Noise Probs: {probs_noise}")
    print(f"Noise Prediction: {recognizer.get_current_emotion_label()}")
    
    print("\nVerification Complete.")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_prediction()
