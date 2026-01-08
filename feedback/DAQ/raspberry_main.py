
import socket
import threading
import struct
import os
import sys
import math
from contextlib import contextmanager

# IMPORTS FOR AUDIO
import pyaudio
import torch
import numpy as np
import sounddevice as sd
import collections
import time
from extract import extract_features_ultimate
from main import EmotionMLP_Best, EMOTION_LABELS, MEAN_PATH, STD_PATH, MODEL_PATH

# IMPORTS FOR VIDEO
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image


@contextmanager
def ignore_stderr():
    """Suppress C-level stderr output (ALSA/JACK warnings)."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        sys.stderr.flush()
        os.dup2(devnull, 2)
        os.close(devnull)
        try:
            yield
        finally:
            os.dup2(old_stderr, 2)
            os.close(old_stderr)
    except Exception:
        yield


# CONFIGURATION FOR AUDIO
SR = 16000           # Sample rate (must match training)
WINDOW_SIZE = 3.0    # Analyze 3 seconds of audio
STEP_SIZE = 0.5      # Update prediction every 0.5 seconds
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.02     # Silence threshold (adjust based on mic noise)
CMVN_WIN = 10  # ~15 seconds if STEP_SIZE=0.5
PROB_WIN = 10
AUDIO_HOST = "0.0.0.0" 
AUDIO_PORT = 8889
FORMAT = pyaudio.paInt16


# CONFIGURATION FOR VIDEO
VIDEO_PORT = 8888
#Configuration video
DEVICE="cpu"
MODEL_VIDEO_PATH = "best_efficientnet_rafdb.pth"
EMOTION_LABELS = ['surprise', 'fear', 'disgust', 'happy', 'sad', 'anger', 'neutral']

# transformations appliquees aux images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


# INITIALISATION OF AUDIO BUFFERS

prob_buffer = collections.deque(maxlen=PROB_WIN)
feat_buffer = collections.deque(maxlen=CMVN_WIN)
buffer = collections.deque(maxlen=int(SR * WINDOW_SIZE))

# LOAD ASSETS
mean = np.load(MEAN_PATH)
std = np.load(STD_PATH)
input_dim = 106

def load_live_model():
    model = EmotionMLP_Best(input_dim=input_dim, num_classes=len(EMOTION_LABELS)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

model = load_live_model()


def audio_callback(indata, frames, time, status):
    """This is called by sounddevice for every block of audio."""
    if status:
        print(status)
    # Flatten and add to buffer
    buffer.extend(indata[:, 0])

def rms_normalize(y, target_rms=0.05):
    rms = np.sqrt(np.mean(y**2)) + 1e-8
    return y * (target_rms / rms)


# Utility function to send video or audio
def send_probs(source, probs):
    msg = {
        "source": source,           # audio or video
        "timestamp": time.time(),
        "probas": probs.tolist()    #
    }
    fusion_socket.sendall(json.dumps(msg).encode())


def load_model(model_path):
    """
    Charge le modèle avec les poids entraînés
    """
    # charge larchitecture, mais sans les poids
    model = models.efficientnet_b0(weights=None)
    
    # modifie la sortie de larchitecture de base
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(num_features, 7)
    )
    
    # charge les poids entraînés
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    print("modele charge ")
    return model

def detect_faces(frame):
    """
    detecte les visages dans l'image avec openCV
    retourne: liste de rectangles (x, y, w, h)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=7,
        minSize=(100, 100) 
    )

    if len(faces) == 0:
        return np.array([])

    return np.array([max(faces, key=lambda face: face[2] * face[3])])

def just_the_face(x, y, w, h, frame):
    margin = int(w * 0.15)
    y1 = max(0, y - margin)
    y2 = min(frame.shape[0], y + h + margin)
    x1 = max(0, x - margin)
    x2 = min(frame.shape[1], x + w + margin)
    
    return frame[y1:y2, x1:x2]



def predict_emotion(face_img, model):
    """
    Prédit l'émotion à partir d'une image de visage
    
    variables:
        face_img: Image BGR d'OpenCV
        model: Modèle PyTorch
        
    retourne:
        emotion_probs: dict {emotion: probability_percentage}
    """
    # Conversion BGR (OpenCV) vers RGB (PIL/PyTorch)
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    # Conversion en PIL Image
    pil_image = Image.fromarray(face_rgb)
    
    # Application des transformations
    input_tensor = transform(pil_image).unsqueeze(0)  # Ajoute la dimension batch au debut (1)
    input_tensor = input_tensor.to(DEVICE)
    
    # Prédiction
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # extraire les probabilites
        probs = probabilities[0].cpu().numpy()
        
        # cree un dictionnaire avec les emotions et leurs probabilites
        emotion_probs = {
            emotion: float(prob * 100) 
            for emotion, prob in zip(EMOTION_LABELS, probs)
        }
    return emotion_probs

def emotion_max(probs):
    emotion = max(probs, key = probs.get)
    confidence = probs[emotion]
    return emotion, confidence


def handle_audio(conn, addr):
    print(f"[Audio] Connexion acceptée de {addr}")
    
    print("Starting emotion detection:")

    # On ignore les erreurs ALSA/JACK au démarrage de PyAudio
    with ignore_stderr():
        p = pyaudio.PyAudio()
    
    try:
        # PyAudio output (for live playback)
        stream = p.open(format=FORMAT,
                        channels=1,
                        rate=SR,
                        output=True,
                        frames_per_buffer=1024)
        
        print("[Audio] Lecture en direct + DEBUG VOLUME...")

        last_print = time.time()

        # -----------------------------
        # Buffers pour emotion detection
        # -----------------------------
        import collections
        audio_buffer = collections.deque(maxlen=int(SR * WINDOW_SIZE))
        feat_buffer = collections.deque(maxlen=CMVN_WIN)
        prob_buffer = collections.deque(maxlen=PROB_WIN)

        # Load model
        model = load_live_model()

        while True:
            data = conn.recv(2048)
            if not data:
                break
            
            # Jouer le son
            stream.write(data)
            
            # Analyse pour DEBUG (VU-Meter)
            if time.time() - last_print > 0.1:
                count = len(data) // 2
                if count > 0:
                    shorts = struct.unpack(f"<{count}h", data) # Little Endian
                    rms = (sum(s*s for s in shorts)/count)**0.5
                    bars = int(rms / 500)
                    vol_str = '|' + '#' * bars + ' ' * (50 - bars) + '|'
                    print(f"[Audio] Vol: {rms:.0f} {vol_str}\r", end="")
                last_print = time.time()
            
            # Feed emotion buffer
            count = len(data) // 2
            if count > 0:
                # Convert bytes -> int16 -> float32
                samples = struct.unpack(f"<{count}h", data)
                samples = np.array(samples, dtype=np.float32) / 32768.0
                audio_buffer.extend(samples)

            if len(audio_buffer) < SR * WINDOW_SIZE:
                continue  # Wait until buffer full

            # Emotion detection logic (copied exactly)
            audio_chunk = np.array(audio_buffer)

            max_vol = np.max(np.abs(audio_chunk))
            if max_vol < THRESHOLD:
                print("Status: Listening (Silence)...", end='\r')
                continue
                
            audio_chunk = audio_chunk / (max_vol + 1e-7)
            audio_chunk = np.append(audio_chunk[0], audio_chunk[1:] - 0.97 * audio_chunk[:-1])

            # Feature extraction
            features = extract_features_ultimate(audio_chunk, sr=SR)
            feat_buffer.append(features)

            if len(feat_buffer) < 5:
                continue

            feat_stack = np.stack(feat_buffer)
            local_mean = feat_stack.mean(axis=0)
            local_std = feat_stack.std(axis=0) + 1e-6
            features = (features - local_mean) / local_std
            features = (features - mean) / std

            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(x)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

            prob_buffer.append(probs)

            if len(prob_buffer) < PROB_WIN:
                print("Stabilizing...", end='\r')
                continue

            prob_stack = np.stack(prob_buffer)
            weights = np.max(prob_stack, axis=1)
            weights = weights / (np.sum(weights) + 1e-8)
            smoothed_probs = np.sum(prob_stack * weights[:, None], axis=0)
            pred_idx = np.argmax(smoothed_probs)
            confidence = smoothed_probs[pred_idx]

            if confidence < 0.30:
                final_emotion = "Neutral/Uncertain"
            else:
                final_emotion = EMOTION_LABELS[pred_idx]

            print(f"Emotion: {final_emotion}, confidence: {confidence:.2f}")

    except Exception as e:
        print(f"\n[Audio] Erreur: {e}")
    finally:
        print("\n[Audio] Fermeture du flux")
        try:
            stream.stop_stream()
            stream.close()
            p.terminate()
        except:
            pass
        conn.close()

    return probs

def handle_video(conn, addr):
    print(f"[Video] Connexion acceptée de {addr}")
    model = load_model(MODEL_VIDEO_PATH)
    try:
        frame_count = 0
    
        emotion_video = "neutral"
        confidence_video = 0.0
        x, y, w, h = 0, 0, 0, 0
        
         
        while True:
            data_len = conn.recv(4)
            if not data_len: 
                break
            
            length = struct.unpack('>I', data_len)[0]
            
            image_data = b''
            while len(image_data) < length:
                packet = conn.recv(length - len(image_data))
                if not packet: return
                image_data += packet
            
            np_arr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            frame = cv2.flip(frame)

            if frame is None:
                continue # Si l'image est corrompue, on passe à la suivante
            
            frame_count += 1
            
            faces_detected = detect_faces(frame)
        
            if len(faces_detected) > 0:
                (x, y, w, h) = faces_detected[0]
                
                if frame_count % 3 == 0:
                
                    face_img = just_the_face(x, y, w, h, frame)
                    
                    if face_img.size > 0:
                        emotion_probs_video = predict_emotion(face_img, model)  
                        emotion_video, confidence_video = emotion_max(emotion_probs_video)              
                        
                        print(emotion_probs_video)
                        print(f"{emotion_video}: {confidence_video}% \n")
                        
            cv2.imshow('Video', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cv2.destroyAllWindows()
                break
        
    except Exception as e:
        print(f"[Video] Erreur: {e}")
    finally:
        print("[Video] Connexion fermée")
        conn.close()



def start_server(port, handler_func, name):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((AUDIO_HOST, port))
        server.listen(1)
        print(f"[{name}] Serveur en écoute sur le port {port}")
    except Exception as e:
        print(f"[{name}] Erreur bind: {e}")
        return

    while True:
        try:
            conn, addr = server.accept()
            thread = threading.Thread(target=handler_func, args=(conn, addr))
            thread.daemon = True
            thread.start()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[{name}] Erreur accept: {e}")



if __name__ == "__main__":
    print("=== SERVEUR LIVE AUDIO (DEBUG MODE) ===")
    
    t_audio = threading.Thread(target=start_server, args=(AUDIO_PORT, handle_audio, "Audio"))
    t_video = threading.Thread(target=start_server, args=(VIDEO_PORT, handle_video, "Video"))
    
    t_audio.daemon = True
    t_video.daemon = True
    
    t_audio.start()
    t_video.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nArrêt...")
