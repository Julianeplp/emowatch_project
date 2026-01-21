import socket
import threading
import time
import queue
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

from config_loader import config
import os
import sys
from contextlib import contextmanager

# Context manager pour supprimer les erreurs ALSA/Jack inutiles
@contextmanager
def no_alsa_err():
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        sys.stderr.flush()
        os.dup2(devnull, 2)
        os.close(devnull)
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)

try:
    import pyaudio
except ImportError:
    logger.warning("PyAudio not found. Local microphone mode will not work.")
    pyaudio = None

class AudioInput:
    """
    Gère l'acquisition audio soit via un flux TCP, soit via le microphone local.
    Maintient un buffer glissant des 3 dernières secondes.
    """
    
    def __init__(self):
        self.mode = config.audio.mode.upper()
        self.port = config.audio.port
        self.sample_rate = config.audio.sample_rate
        self.channels = config.audio.channels
        self.chunk_size = config.audio.chunk_size
        
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        
        # Buffer circulaire pour 3 secondes d'audio
        # Taille du buffer en nombre d'échantillons
        self.buffer_duration = 3.0 # secondes
        self.buffer_size = int(self.sample_rate * self.buffer_duration)
        self.audio_buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self.buffer_lock = threading.Lock()
        self.buffer_index = 0
        
        # Subscriptions for streaming
        self.subscribers = []
        self.subscribers_lock = threading.Lock()
        
        # TCP specific
        self.server_socket = None
        
        # Local Microphone specific
        self.pa = None
        self.stream = None

    def start(self):
        if self.is_running:
            return
        
        self.is_running = True
        
        if self.mode == "TCP":
            self.thread = threading.Thread(target=self._run_tcp_server, daemon=True)
            self.thread.start()
            logger.info(f"[Audio] Serveur TCP démarré sur le port {self.port}")
            
        elif self.mode == "LOCAL":
            if pyaudio is None:
                logger.error("[Audio] PyAudio manquant, impossible de démarrer en mode LOCAL")
                self.is_running = False
                return
            self.thread = threading.Thread(target=self._run_local_mic, daemon=True)
            self.thread.start()
            logger.info("[Audio] Capture microphone local démarrée")
            
        else:
            logger.error(f"[Audio] Mode inconnu: {self.mode}")
            self.is_running = False

    def stop(self):
        if not self.is_running:
            return  # Déjà arrêté, ne rien faire
            
        self.is_running = False
        
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        
        # 1. D'abord fermer le stream pour débloquer le thread (read va échouer)
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
                
        # 2. Attendre que le thread finisse PROPREMENT
        if self.thread:
            self.thread.join(timeout=2.0)
            
        # 3. Seulement ensuite, terminer PyAudio
        if self.pa:
            try:
                self.pa.terminate()
            except:
                pass

        logger.info("[Audio] Arrêté")

    def get_audio_block(self) -> np.ndarray:
        """
        Récupère les 3 dernières secondes d'audio.
        Retourne un tableau numpy de float32.
        """
        with self.buffer_lock:
            # On veut retourner le buffer ordonné chronologiquement
            # Le buffer est circulaire, donc on doit le réarranger
            return np.roll(self.audio_buffer, -self.buffer_index)

    def subscribe(self) -> queue.Queue:
        """
        Retourne une Queue qui recevra les chunks audio (bytes) en temps réel.
        """
        # Queue bornée pour éviter l'accumulation de latence
        q = queue.Queue(maxsize=5) 
        with self.subscribers_lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self.subscribers_lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def _notify_subscribers(self, audio_chunk: np.ndarray):
        """
        Convertit le chunk en bytes (PCM 16-bit) et l'envoie aux abonnés.
        """
        # Conversion float32 -> int16 pour le streaming WAV standard
        pcm_data = (audio_chunk * 32767).astype(np.int16).tobytes()
        
        with self.subscribers_lock:
            for q in self.subscribers:
                try:
                    q.put_nowait(pcm_data)
                except queue.Full:
                    # Si la queue est pleine, on vide tout pour repartir sur du frais (latence minimale)
                    # Ou on drop juste le plus vieux ?
                    # Pour du temps réel strict, mieux vaut dropper.
                    try:
                        q.get_nowait() # On enlève le plus vieux
                        q.put_nowait(pcm_data) # On met le nouveau
                    except:
                        pass

    def _update_buffer(self, new_data: np.ndarray):
        """
        Ajoute de nouvelles données au buffer circulaire.
        new_data doit être un tableau numpy de float32.
        """
        if new_data.size == 0:
            return
            
        # 1. Mise à jour du buffer circulaire (pour l'IA)
        with self.buffer_lock:
            # Si les nouvelles données sont plus grandes que le buffer, on garde juste la fin
            if new_data.size >= self.buffer_size:
                self.audio_buffer[:] = new_data[-self.buffer_size:]
                self.buffer_index = 0
            else:
                # Sinon on remplit circulairement
                remaining_space = self.buffer_size - self.buffer_index
                
                if new_data.size <= remaining_space:
                    self.audio_buffer[self.buffer_index:self.buffer_index + new_data.size] = new_data
                    self.buffer_index += new_data.size
                else:
                    # On remplit jusqu'à la fin
                    self.audio_buffer[self.buffer_index:] = new_data[:remaining_space]
                    # Et on boucle au début
                    overflow = new_data.size - remaining_space
                    self.audio_buffer[:overflow] = new_data[remaining_space:]
                    self.buffer_index = overflow
                    
            if self.buffer_index >= self.buffer_size:
                self.buffer_index = 0
        
        # 2. Notification des abonnés (pour le Web Streaming)
        self._notify_subscribers(new_data)

    def _run_tcp_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.server_socket.bind(('0.0.0.0', self.port))
            self.server_socket.listen(1)
            logger.info(f"[Audio] Serveur TCP en écoute sur le port {self.port}")
        except Exception as e:
            logger.error(f"[Audio] Erreur bind TCP: {e}")
            self.is_running = False
            return

        logger.info("[Audio] En attente de connexions...")
        waiting_logged = True  # Pour ne pas spammer les logs
        while self.is_running:
            try:
                self.server_socket.settimeout(1.0)
                try:
                    if not waiting_logged:
                        logger.info("[Audio] En attente d'un client...")
                        waiting_logged = True
                    conn, addr = self.server_socket.accept()
                    waiting_logged = False  # Réinitialiser pour la prochaine attente
                except socket.timeout:
                    continue
                
                logger.info(f"[Audio] Connexion acceptée de {addr}")
                self._handle_tcp_client(conn)
                logger.info("[Audio] Client déconnecté, retour en mode écoute...")
                
            except Exception as e:
                if self.is_running:  # Ne logger que si ce n'est pas un arrêt volontaire
                    logger.error(f"[Audio] Erreur accept: {e}")
                    time.sleep(1)  # Pause avant de réessayer
        
        logger.info("[Audio] Serveur TCP arrêté")

    def _handle_tcp_client(self, conn):
        """Gère la communication avec un client TCP connecté."""
        try:
            conn.settimeout(5.0)  # Timeout pour détecter les clients zombies
            while self.is_running:
                try:
                    # On lit par chunks
                    data = conn.recv(4096)
                    if not data:
                        logger.info("[Audio] Client a fermé la connexion (pas de données)")
                        break
                    
                    # Supposons que les données arrivent en int16 (standard PCM)
                    # On convertit en float32 normalisé entre -1 et 1
                    audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    self._update_buffer(audio_chunk)
                    
                except socket.timeout:
                    logger.warning("[Audio] Timeout réception (5s) - Client considéré déconnecté")
                    break
                except Exception as e:
                    logger.warning(f"[Audio] Erreur lors de la réception: {e}")
                    break
                
        except Exception as e:
            logger.error(f"[Audio] Erreur client TCP: {e}")
        finally:
            try:
                conn.close()
            except:
                pass
            logger.info("[Audio] Connexion client fermée, prêt pour une nouvelle connexion")

    def _run_local_mic(self):
        # On supprime les logs ALSA bruyants lors de l'init
        with no_alsa_err():
            self.pa = pyaudio.PyAudio()
        
        try:
            self.stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
        except Exception as e:
            logger.error(f"[Audio] Erreur ouverture micro: {e}")
            self.is_running = False
            return

        while self.is_running:
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                self._update_buffer(audio_chunk)
            except Exception as e:
                logger.error(f"[Audio] Erreur lecture micro: {e}")
                time.sleep(0.1)
