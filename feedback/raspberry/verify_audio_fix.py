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

# --- MOCKING MISSING LIBRARIES ---
from unittest.mock import MagicMock
sys.modules["soundfile"] = MagicMock()
sys.modules["pyaudio"] = MagicMock()

# Mock transformers
mock_transformers = MagicMock()
msg = "Transformers Mock"
mock_processor = MagicMock()
mock_extractor = MagicMock()

# Mock processor behavior
# processor(audio, ..., return_tensors="pt") -> {"input_values": tensor}
def mock_proc_call(*args, **kwargs):
    # Retrieve torch from sys.modules or global if available, else Mock
    tor = sys.modules.get("torch", MagicMock())
    return {"input_values": tor.randn(1, 16000)}

mock_processor.from_pretrained.return_value = mock_processor
mock_processor.side_effect = mock_proc_call

# Mock extractor behavior
# extractor(**inputs) -> outputs.last_hidden_state
mock_outputs = MagicMock()
def mock_extractor_call(*args, **kwargs):
    tor = sys.modules.get("torch", MagicMock())
    # Return (Batch, Time, 1024) - Wav2Vec Large output
    mock_outputs.last_hidden_state = tor.randn(1, 49, 1024) 
    return mock_outputs

mock_extractor.from_pretrained.return_value = mock_extractor
mock_extractor.side_effect = mock_extractor_call

mock_transformers.Wav2Vec2Processor = mock_processor
mock_transformers.Wav2Vec2Model = mock_extractor
sys.modules["transformers"] = mock_transformers

try:
    from audio_emotion_recognizer import AudioEmotionRecognizer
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
