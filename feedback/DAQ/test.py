import socket
import threading
import struct
import time
import os
import sys

try:
    import pyaudio
except ImportError:
    print("============ ERREUR MANQUANTE ============")
    print("Le module 'pyaudio' est nécessaire pour la lecture en direct.")
    print("Installation sur Raspberry Pi / Linux :")
    print("   sudo apt-get update")
    print("   sudo apt-get install python3-pyaudio portaudio19-dev")
    print("   pip install pyaudio")
    print("==========================================")
    sys.exit(1)

# Configuration
HOST = '0.0.0.0' 
PORT_VIDEO = 8888
PORT_AUDIO = 8889

# Configuration Audio
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16 

from contextlib import contextmanager

@contextmanager
def ignore_stderr():
    """Suppress C-level stderr output (ALSA/JACK warnings)."""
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

def handle_audio(conn, addr):
    print(f"[Audio] Connexion acceptée de {addr}")
    
    # On ignore les erreurs ALSA/JACK au démarrage de PyAudio
    with ignore_stderr():
        p = pyaudio.PyAudio()
    
    try:
        # Ouvrir le flux audio en sortie (Output)
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=SAMPLE_RATE,
                        output=True,
                        frames_per_buffer=1024)
        
        print("[Audio] Lecture en direct (Stream ouvert)...")
        # Augmenter la priorité des buffers si possible ou lire en boucle serrée
        
        while True:
            # On lit par paquets conformes à l'envoi ESP32 (souvent 1024 ou 2048 bytes)
            # Pour éviter la latence, on écrit directement dans le stream
            data = conn.recv(2048)
            if not data:
                break
            
            stream.write(data)
            
    except Exception as e:
        print(f"[Audio] Erreur: {e}")
    finally:
        print("[Audio] Fermeture du flux")
        try:
            stream.stop_stream()
            stream.close()
            p.terminate()
        except:
            pass
        conn.close()

def handle_video(conn, addr):
    print(f"[Video] Connexion acceptée de {addr}")
    try:
        frame_count = 0
        while True:
            # 1. Lire la taille (4 bytes)
            data_len = conn.recv(4)
            if not data_len: break
            
            length = struct.unpack('>I', data_len)[0]
            
            # 2. Lire l'image
            image_data = b''
            while len(image_data) < length:
                packet = conn.recv(length - len(image_data))
                if not packet: return
                image_data += packet
            
            frame_count += 1
            # On n'affiche qu'un log toutes les 10 frames pour ne pas spammer si video rapide
            if frame_count % 10 == 0:
                print(f"[Video] Frame {frame_count} reçue ({length} bytes)")
            
    except Exception as e:
        print(f"[Video] Erreur: {e}")
    finally:
        print("[Video] Connexion fermée")
        conn.close()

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
    print("=== SERVEUR LIVE AUDIO & VIDEO ===")
    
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
