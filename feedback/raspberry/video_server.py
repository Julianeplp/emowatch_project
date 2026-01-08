import socket
import threading
import struct
import time
import sys
try:
    import cv2
    import numpy as np
except ImportError:
    print("============ ERREUR MANQUANTE ============")
    print("Les modules 'opencv-python' et 'numpy' sont nécessaires pour la vidéo.")
    sys.exit(1)
    sys.exit(1)

from config_loader import config
class VideoServer:
    def __init__(self, port=None):
        self.host = '0.0.0.0'
        self.port = port if port else config.video.port
        self.is_running = False
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        self.server_socket = None
        self.thread = None

    def start(self):
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._run_server, daemon=True)
        self.thread.start()
        print(f"[Video] Serveur démarré sur le port {self.port}")

    def stop(self):
        self.is_running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        cv2.destroyAllWindows()

    def get_latest_frame(self):
        with self.frame_lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def _run_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)
        except Exception as e:
            print(f"[Video] Erreur bind: {e}")
            self.is_running = False
            return

        while self.is_running:
            try:
                self.server_socket.settimeout(1.0)
                try:
                    conn, addr = self.server_socket.accept()
                except socket.timeout:
                    continue
                
                self._handle_client(conn, addr)
            except Exception as e:
                print(f"[Video] Erreur accept: {e}")

    def _handle_client(self, conn, addr):
        print(f"[Video] Connexion acceptée de {addr}")
        try:
            while self.is_running:
                data_len = conn.recv(4)
                if not data_len: break
                
                length = struct.unpack('>I', data_len)[0]
                
                image_data = b''
                while len(image_data) < length:
                    packet = conn.recv(length - len(image_data))
                    if not packet: return
                    image_data += packet
                
                # Décodage
                nparr = np.frombuffer(image_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    with self.frame_lock:
                        self.latest_frame = frame
                    
                    if config.debug.video:
                        # Affichage debug local (optionnel, peut être commenté si headless)
                        cv2.imshow('Video Stream Debug', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            self.stop()
                            break
                
        except Exception as e:
            print(f"[Video] Erreur client: {e}")
        finally:
            print("[Video] Connexion client fermée")
            conn.close()

if __name__ == "__main__":
    server = VideoServer()
    server.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nArrêt...")
        server.stop()
