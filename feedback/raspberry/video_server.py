import socket
import threading
import struct
import time
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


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
        logger.info(f"[Video] Serveur démarré sur le port {self.port}")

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
            logger.info(f"[Video] Serveur TCP en écoute sur le port {self.port}")
        except Exception as e:
            logger.error(f"[Video] Erreur bind: {e}")
            self.is_running = False
            return

        logger.info("[Video] En attente de connexions...")
        waiting_logged = True  # Pour ne pas spammer les logs
        while self.is_running:
            try:
                self.server_socket.settimeout(1.0)
                try:
                    if not waiting_logged:
                        logger.info("[Video] En attente d'un client...")
                        waiting_logged = True
                    conn, addr = self.server_socket.accept()
                    waiting_logged = False  # Réinitialiser pour la prochaine attente
                except socket.timeout:
                    continue
                
                self._handle_client(conn, addr)
                logger.info("[Video] Client déconnecté, retour en mode écoute...")
                
            except Exception as e:
                if self.is_running:  # Ne logger que si ce n'est pas un arrêt volontaire
                    logger.error(f"[Video] Erreur accept: {e}")
                    time.sleep(1)  # Pause avant de réessayer
        
        logger.info("[Video] Serveur TCP arrêté")

    def _handle_client(self, conn, addr):
        """Gère la communication avec un client vidéo connecté."""
        logger.info(f"[Video] Connexion acceptée de {addr}")
        try:
            conn.settimeout(5.0)  # Timeout pour détecter les clients zombies
            while self.is_running:
                try:
                    data_len = conn.recv(4)
                    if not data_len:
                        logger.info("[Video] Client a fermé la connexion (pas de données)")
                        break
                    
                    length = struct.unpack('>I', data_len)[0]
                    
                    image_data = b''
                    while len(image_data) < length:
                        packet = conn.recv(length - len(image_data))
                        if not packet:
                            logger.info("[Video] Connexion perdue pendant la réception")
                            break  # Sortir de la boucle interne, pas de toute la fonction
                        image_data += packet
                    
                    # Décodage
                    nparr = np.frombuffer(image_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    # Retourner l'image de 180 degrés
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                    
                    if frame is not None:
                        with self.frame_lock:
                            self.latest_frame = frame
                    
                except socket.timeout:
                    logger.warning("[Video] Timeout réception (5s) - Client considéré déconnecté")
                    break
                except Exception as e:
                    logger.error(f"[Video] Erreur lors de la réception: {e}")
                    break
                
        except Exception as e:
            logger.error(f"[Video] Erreur client: {e}")
        finally:
            try:
                conn.close()
            except:
                pass
            logger.info("[Video] Connexion client fermée, prêt pour une nouvelle connexion")

if __name__ == "__main__":
    server = VideoServer()
    server.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nArrêt...")
        server.stop()
