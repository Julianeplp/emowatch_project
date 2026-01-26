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
    """
    TCP server that receives video frames from a remote client.
    Stores the latest frame in memory for processing.
    """
    def __init__(self, port=None):
        self.host = '0.0.0.0'  # Listen on all network interfaces
        self.port = port if port else config.video.port
        self.is_running = False
        self.latest_frame = None  # Most recent frame received
        self.frame_lock = threading.Lock()  # Protect frame access across threads
        self.server_socket = None
        self.thread = None

    def start(self):
        """Start the video server in a background thread"""
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._run_server, daemon=True)
        self.thread.start()
        logger.info(f"[Video] Server started on port {self.port}")

    def stop(self):
        """Stop the server and cleanup resources"""
        self.is_running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except:
                pass
        cv2.destroyAllWindows()

    def get_latest_frame(self):
        """
        Thread-safe access to the most recent frame.
        Returns a copy to avoid race conditions.
        """
        with self.frame_lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def _run_server(self):
        """Main server loop that accepts client connections"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(1)  # Allow 1 pending connection
            logger.info(f"[Video] TCP server listening on port {self.port}")
        except Exception as e:
            logger.error(f"[Video] Bind error: {e}")
            self.is_running = False
            return

        logger.info("[Video] Waiting for connections...")
        waiting_logged = True  # Avoid spamming logs
        while self.is_running:
            try:
                self.server_socket.settimeout(1.0)  # Non-blocking accept with timeout
                try:
                    if not waiting_logged:
                        logger.info("[Video] Waiting for client...")
                        waiting_logged = True
                    conn, addr = self.server_socket.accept()
                    waiting_logged = False  # Reset for next wait
                except socket.timeout:
                    continue  # Check is_running and retry
                
                self._handle_client(conn, addr)
                logger.info("[Video] Client disconnected, back to listening...")
                
            except Exception as e:
                if self.is_running:  # Only log if not intentional shutdown
                    logger.error(f"[Video] Accept error: {e}")
                    time.sleep(1)  # Pause before retry
        
        logger.info("[Video] TCP server stopped")

    def _handle_client(self, conn, addr):
        """
        Handles communication with connected video client.
        Protocol: [4 bytes length][JPEG data]
        """
        logger.info(f"[Video] Connection accepted from {addr}")
        try:
            conn.settimeout(5.0)  # Timeout to detect zombie clients
            while self.is_running:
                try:
                    # First read 4 bytes containing image size
                    data_len = conn.recv(4)
                    if not data_len:
                        logger.info("[Video] Client closed connection (no data)")
                        break
                    
                    # Unpack big-endian unsigned int
                    length = struct.unpack('>I', data_len)[0]
                    
                    # Read the full image data in chunks
                    image_data = b''
                    while len(image_data) < length:
                        packet = conn.recv(length - len(image_data))
                        if not packet:
                            logger.info("[Video] Connection lost during receive")
                            break  # Exit inner loop
                        image_data += packet
                    
                    # Decode JPEG bytes to OpenCV image
                    nparr = np.frombuffer(image_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    # Rotate image 180 degrees (camera mounted upside down)
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    
                    # Store latest frame with thread safety
                    if frame is not None:
                        with self.frame_lock:
                            self.latest_frame = frame
                    
                except socket.timeout:
                    logger.warning("[Video] Receive timeout (5s), client considered disconnected")
                    break
                except Exception as e:
                    logger.error(f"[Video] Receive error: {e}")
                    break
                
        except Exception as e:
            logger.error(f"[Video] Client error: {e}")
        finally:
            try:
                conn.close()
            except:
                pass
            logger.info("[Video] Client connection closed, ready for new connection")

if __name__ == "__main__":
    # Standalone mode for testing
    server = VideoServer()
    server.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nStopping...")
        server.stop()
