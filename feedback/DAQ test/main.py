import socket
import threading
import struct
import time
import os
import sys
import math
from contextlib import contextmanager

try:
    import pyaudio
except ImportError:
    print("============ ERREUR MANQUANTE ============")
    print("Le module 'pyaudio' est nécessaire pour la lecture en direct.")
    sys.exit(1)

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

# Configuration
HOST = '0.0.0.0' 
PORT_VIDEO = 8888
PORT_AUDIO = 8889

# Configuration Audio
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16 
VOLUME_GAIN = 4.0 # Facteur d'amplification 

def handle_audio(conn, addr):
    print(f"[Audio] Connexion acceptée de {addr}")
    
    # On ignore les erreurs ALSA/JACK au démarrage de PyAudio
    with ignore_stderr():
        p = pyaudio.PyAudio()
    
    try:
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=SAMPLE_RATE,
                        output=True,
                        frames_per_buffer=1024)
        
        print("[Audio] Lecture en direct + DEBUG VOLUME...")
        
        last_print = time.time()
        
        while True:
            data = conn.recv(2048)
            if not data:
                break
            
            # 0. Amplification numérique
            count = len(data) // 2
            if count > 0:
                shorts = struct.unpack(f"<{count}h", data)
                
                # Appliquer le gain et clamper pour éviter l'overflow
                boosted_shorts = []
                for s in shorts:
                    val = int(s * VOLUME_GAIN)
                    if val > 32767: val = 32767
                    elif val < -32768: val = -32768
                    boosted_shorts.append(val)
                
                # Re-packer en bytes pour la lecture
                data = struct.pack(f"<{count}h", *boosted_shorts)

            # 1. Jouer le son
            stream.write(data)
            
            # 2. Analyse pour DEBUG (VU-Meter)
            # On ne calcule que toutes les 100ms pour pas spammer
            if time.time() - last_print > 0.1:
                # Convertir bytes en samples (16-bit signed)
                count = len(data) // 2
                if count > 0:
                    shorts = struct.unpack(f"<{count}h", data) # Little Endian pour I2S ESP32 par defaut
                    
                    # Calcul RMS (Root Mean Square) approximatif
                    sum_sq = sum(s*s for s in shorts)
                    rms = math.sqrt(sum_sq / count)
                    
                    # Affichage d'une barre de volume
                    # RMS varie de 0 à 32768 environ
                    bars = int(rms / 500) 
                    vol_str = '|' + '#' * bars + ' ' * (50 - bars) + '|'
                    print(f"[Audio] Vol: {rms:.0f} {vol_str}\r", end="")
                    
                last_print = time.time()
            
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

try:
    import cv2
    import numpy as np
except ImportError:
    print("============ ERREUR MANQUANTE ============")
    print("Les modules 'opencv-python' et 'numpy' sont nécessaires pour la vidéo.")
    sys.exit(1)

def handle_video(conn, addr):
    print(f"[Video] Connexion acceptée de {addr}")
    try:
        frame_count = 0
        while True:
            data_len = conn.recv(4)
            if not data_len: break
            
            length = struct.unpack('>I', data_len)[0]
            
            image_data = b''
            while len(image_data) < length:
                packet = conn.recv(length - len(image_data))
                if not packet: return
                image_data += packet
            
            # Décodage et affichage avec OpenCV
            nparr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                cv2.imshow('Video Stream Debug', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 10 == 0:
                # \r pour ne pas casser la ligne du VU-meter audio
                pass 
                # print(f"[Video] Frame {frame_count} ({length} bytes)") 
            
    except Exception as e:
        print(f"[Video] Erreur: {e}")
    finally:
        print("[Video] Connexion fermée")
        conn.close()
        cv2.destroyAllWindows()

def start_server(port, handler_func, name):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((HOST, port))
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
    
    t_audio = threading.Thread(target=start_server, args=(PORT_AUDIO, handle_audio, "Audio"))
    t_video = threading.Thread(target=start_server, args=(PORT_VIDEO, handle_video, "Video"))
    
    t_audio.daemon = True
    t_video.daemon = True
    
    t_audio.start()
    t_video.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nArrêt...")
