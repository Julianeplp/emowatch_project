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

# Context manager to suppress noisy ALSA/Jack errors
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
    Handles audio acquisition via TCP stream or local microphone.
    Maintains a sliding buffer of the last 3 seconds.
    """
    
    def __init__(self):
        self.mode = config.audio.mode.upper()
        self.port = config.audio.port
        self.sample_rate = config.audio.sample_rate
        self.channels = config.audio.channels
        self.chunk_size = config.audio.chunk_size
        
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        
        # Circular buffer for 3 seconds of audio
        self.buffer_duration = 3.0  # seconds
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
            logger.info(f"[Audio] TCP server started on port {self.port}")
            
        elif self.mode == "LOCAL":
            if pyaudio is None:
                logger.error("[Audio] PyAudio missing, cannot start LOCAL mode")
                self.is_running = False
                return
            self.thread = threading.Thread(target=self._run_local_mic, daemon=True)
            self.thread.start()
            logger.info("[Audio] Local microphone capture started")
            
        else:
            logger.error(f"[Audio] Unknown mode: {self.mode}")
            self.is_running = False

    def stop(self):
        if not self.is_running:
            return  # Already stopped, nothing to do
            
        self.is_running = False
        
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        
        # Close stream first to unblock the thread (read will fail)
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
                
        # Wait for thread to finish cleanly
        if self.thread:
            self.thread.join(timeout=2.0)
            
        # Only then terminate PyAudio
        if self.pa:
            try:
                self.pa.terminate()
            except:
                pass

        logger.info("[Audio] Stopped")

    def get_audio_block(self) -> np.ndarray:
        """
        Returns the last 3 seconds of audio.
        Returns a numpy array of float32.
        """
        with self.buffer_lock:
            # Return buffer in chronological order
            # Buffer is circular, so we need to rearrange it
            return np.roll(self.audio_buffer, -self.buffer_index)

    def subscribe(self) -> queue.Queue:
        """
        Returns a Queue that will receive audio chunks (bytes) in real time.
        """
        # Bounded queue to avoid latency buildup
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
        Converts chunk to bytes (PCM 16-bit) and sends to subscribers.
        """
        # Convert float32 to int16 for standard WAV streaming
        pcm_data = (audio_chunk * 32767).astype(np.int16).tobytes()
        
        with self.subscribers_lock:
            for q in self.subscribers:
                try:
                    q.put_nowait(pcm_data)
                except queue.Full:
                    # If queue is full, drop oldest to minimize latency
                    try:
                        q.get_nowait()  # Remove oldest
                        q.put_nowait(pcm_data)  # Add new
                    except:
                        pass

    def _update_buffer(self, new_data: np.ndarray):
        """
        Adds new data to the circular buffer.
        new_data must be a numpy array of float32.
        """
        if new_data.size == 0:
            return
            
        # Update circular buffer for AI processing
        with self.buffer_lock:
            # If new data is larger than buffer, keep only the end
            if new_data.size >= self.buffer_size:
                self.audio_buffer[:] = new_data[-self.buffer_size:]
                self.buffer_index = 0
            else:
                # Otherwise fill circularly
                remaining_space = self.buffer_size - self.buffer_index
                
                if new_data.size <= remaining_space:
                    self.audio_buffer[self.buffer_index:self.buffer_index + new_data.size] = new_data
                    self.buffer_index += new_data.size
                else:
                    # Fill to the end
                    self.audio_buffer[self.buffer_index:] = new_data[:remaining_space]
                    # Wrap around to beginning
                    overflow = new_data.size - remaining_space
                    self.audio_buffer[:overflow] = new_data[remaining_space:]
                    self.buffer_index = overflow
                    
            if self.buffer_index >= self.buffer_size:
                self.buffer_index = 0
        
        # Notify subscribers for web streaming
        self._notify_subscribers(new_data)

    def _run_tcp_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.server_socket.bind(('0.0.0.0', self.port))
            self.server_socket.listen(1)
            logger.info(f"[Audio] TCP server listening on port {self.port}")
        except Exception as e:
            logger.error(f"[Audio] TCP bind error: {e}")
            self.is_running = False
            return

        logger.info("[Audio] Waiting for connections...")
        waiting_logged = True  # Avoid spamming logs
        while self.is_running:
            try:
                self.server_socket.settimeout(1.0)
                try:
                    if not waiting_logged:
                        logger.info("[Audio] Waiting for client...")
                        waiting_logged = True
                    conn, addr = self.server_socket.accept()
                    waiting_logged = False  # Reset for next wait
                except socket.timeout:
                    continue
                
                logger.info(f"[Audio] Connection accepted from {addr}")
                self._handle_tcp_client(conn)
                logger.info("[Audio] Client disconnected, back to listening...")
                
            except Exception as e:
                if self.is_running:  # Only log if not intentional shutdown
                    logger.error(f"[Audio] Accept error: {e}")
                    time.sleep(1)  # Pause before retry
        
        logger.info("[Audio] TCP server stopped")

    def _handle_tcp_client(self, conn):
        """Handles communication with connected TCP client."""
        try:
            conn.settimeout(5.0)  # Timeout to detect zombie clients
            while self.is_running:
                try:
                    # Read in chunks
                    data = conn.recv(4096)
                    if not data:
                        logger.info("[Audio] Client closed connection (no data)")
                        break
                    
                    # Assume data arrives as int16 (standard PCM)
                    # Convert to float32 normalized between -1 and 1
                    audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    self._update_buffer(audio_chunk)
                    
                except socket.timeout:
                    logger.warning("[Audio] Receive timeout (5s), client considered disconnected")
                    break
                except Exception as e:
                    logger.warning(f"[Audio] Receive error: {e}")
                    break
                
        except Exception as e:
            logger.error(f"[Audio] TCP client error: {e}")
        finally:
            try:
                conn.close()
            except:
                pass
            logger.info("[Audio] Client connection closed, ready for new connection")

    def _run_local_mic(self):
        # Suppress noisy ALSA logs during init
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
            logger.error(f"[Audio] Microphone open error: {e}")
            self.is_running = False
            return

        while self.is_running:
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                self._update_buffer(audio_chunk)
            except Exception as e:
                logger.error(f"[Audio] Microphone read error: {e}")
                time.sleep(0.1)