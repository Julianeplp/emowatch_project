import asyncio
from bleak import BleakClient, BleakScanner
from datetime import datetime
from typing import Optional
import logging
import time
import numpy as np

from face_detector import FaceDetector
from emotion_recognizer import EmotionRecognizer

logger = logging.getLogger(__name__)

# ... (Les UUIDs sont inchangés) ...
SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
MODE_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a7"
EMOTION_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
TIME_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26b1"
DATE_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26b2"

class SmartwatchBLEManager:
    
    def __init__(self, device_name: str = "EmotionWatch", model_path: str = "best_model.h5"):
        self.device_name = device_name
        self.client: Optional[BleakClient] = None
        self.device_address: Optional[str] = None
        self.mode = "default"
        
        self.emotion_recognizer = EmotionRecognizer(model_path=model_path)
        self.face_detector = FaceDetector(detection_time=3.0, absence_time=5.0)
        
        self.face_detector.set_callbacks(
            on_start=self._on_face_detected,
            on_end=self._on_face_lost,
            on_face_found=self._on_face_update # <--- Cette liaison est la clé
        )
        
        self.is_running = False
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        
        self.ble_enabled = True
    
    def _on_face_detected(self):
        self.set_mode("conversation")
    
    def _on_face_lost(self):
        self.set_mode("default")

    def _on_face_update(self, frame: np.ndarray, faces: list):
        """
        Callback non-bloquant. Appelé à haute fréquence par FaceDetector.
        """        
        if self.mode != "conversation" or len(faces) == 0:
            return
            
        try:
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            self.emotion_recognizer.queue_frame_for_analysis(face_roi)
            
        except Exception as e:
            logger.warning(f"Erreur dans _on_face_update: {e}")
    
    async def scan_and_connect(self) -> bool:
        logger.info(f"Recherche de {self.device_name}...")
        try:
            devices = await BleakScanner.discover(timeout=10.0)
            for device in devices:
                if device.name and self.device_name in device.name:
                    self.device_address = device.address
                    logger.info(f"Smartwatch trouvée: {device.name} ({device.address})")
                    break
            if not self.device_address:
                logger.error("Smartwatch non trouvée")
                return False
            self.client = BleakClient(self.device_address)
            await self.client.connect()
            logger.info("Connecté à la smartwatch!")
            await self.send_time()
            await self.send_date()
            await self.set_mode(self.mode)
            return True
        except Exception as e:
            logger.error(f"Erreur de connexion: {e}")
            return False
    
    async def send_time(self):
        if not self.client or not self.client.is_connected: return
        try:
            now = datetime.now()
            time_str = f"{now.hour:02}:{now.minute:02}:{now.second:02}"
            await self.client.write_gatt_char(TIME_CHARACTERISTIC_UUID, time_str.encode())
            logger.info(f"Heure envoyée: {time_str}")
        except Exception as e: logger.error(f"Erreur d'envoi de l'heure: {e}")
            
    async def send_date(self):
        if not self.client or not self.client.is_connected: return
        try:
            now = datetime.now()
            date_str = f"{now.day:02}/{now.month:02}/{now.year:04}"
            await self.client.write_gatt_char(DATE_CHARACTERISTIC_UUID, date_str.encode())
            logger.info(f"Date envoyée: {date_str}")
        except Exception as e: logger.error(f"Erreur d'envoi de la date: {e}")
    
    async def send_emotion(self, emotion_id: int):
        if not self.client or not self.client.is_connected or self.mode != "conversation": return
        try:
            await self.client.write_gatt_char(EMOTION_CHARACTERISTIC_UUID, emotion_id.to_bytes(1, byteorder='little'))
            logger.info(f"Émotion envoyée (ID): {emotion_id}")
        except Exception as e: logger.error(f"Erreur d'envoi de l'émotion: {e}")
    
    async def set_mode(self, mode: str):
        """Change le mode (synchrone) et planifie l'envoi BLE si activé."""
        if mode not in ["conversation", "default"]: 
            logger.warning(f"Mode invalide: {mode}")
            return
        
        self.mode = mode
        logger.info(f"Mode changé: {mode}")


        if self.ble_enabled and self.loop and self.loop.is_running():
            logger.debug("Planification de l'envoi du mode BLE...")
            asyncio.run_coroutine_threadsafe(self._async_send_mode(mode), self.loop)

    async def _async_send_mode(self, mode: str):
        """Partie asynchrone pour envoyer le mode via BLE."""
        mode_id = 1 if mode == "conversation" else 0
        try:
            if self.client and self.client.is_connected:
                await self.client.write_gatt_char(MODE_CHARACTERISTIC_UUID, mode_id.to_bytes(1, byteorder='little'))
                logger.info(f"Mode envoyé via BLE: {mode} (ID: {mode_id})")
        except Exception as e:
            logger.error(f"Erreur d'envoi du mode BLE: {e}")

    async def emotion_loop(self):
        """Boucle pour envoyer les émotions (BLE) toutes les 2 secondes"""
        while self.is_running:
            if self.mode == "conversation" and self.client and self.client.is_connected:
                emotion_id = self.emotion_recognizer.get_current_emotion_index()
                await self.send_emotion(emotion_id)
            await asyncio.sleep(2)
            
    async def start(self):
        """Démarre le gestionnaire BLE (uniquement la boucle BLE)."""
        # <--- MODIFIÉ: On enlève face_detector.start()
        self.is_running = True
        self.loop = asyncio.get_event_loop()
        
        while self.is_running:
            if not self.client or not self.client.is_connected:
                logger.info("Tentative de connexion BLE...")
                connected = await self.scan_and_connect()
                if not connected:
                    logger.warning("Réessai BLE dans 5 secondes...")
                    await asyncio.sleep(5)
                    continue
            await asyncio.sleep(1)

    async def start_dummy_loop(self):
        """Démarre une boucle asyncio 'vide' pour les callbacks si BLE est désactivé."""
        self.is_running = True
        self.ble_enabled = False # Confirme que le BLE est désactivé
        self.loop = asyncio.get_event_loop()
        logger.info("Mode BLE désactivé. L'application tourne (analyse IA + Web).")
        
        while self.is_running:
            await asyncio.sleep(3600) # Garde la boucle asyncio en vie
            
    async def stop(self):
        """Arrête le gestionnaire BLE."""
        # <--- MODIFIÉ: On enlève face_detector.stop()
        self.is_running = False
        if self.client and self.client.is_connected:
            await self.client.disconnect()
            logger.info("Déconnecté")