import asyncio
from bleak import BleakClient, BleakScanner
from datetime import datetime
from typing import Optional
import logging
import time
import numpy as np
from face_detector import FaceDetector
from video_emotion_recognizer import VideoEmotionRecognizer
from audio_input import AudioInput
from audio_emotion_recognizer import AudioEmotionRecognizer
from config_loader import config
from emotion_fusion import EmotionFusion

logger = logging.getLogger(__name__)

# UUIDs from config
SERVICE_UUID = config.communication.ble.service_uuid
MODE_CHARACTERISTIC_UUID = config.communication.ble.mode_characteristic_uuid
EMOTION_CHARACTERISTIC_UUID = config.communication.ble.emotion_characteristic_uuid
TIME_CHARACTERISTIC_UUID = config.communication.ble.time_characteristic_uuid
DATE_CHARACTERISTIC_UUID = config.communication.ble.date_characteristic_uuid
CONFIDENCE_CHARACTERISTIC_UUID = config.communication.ble.confidence_characteristic_uuid

EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']


class SmartwatchBLEManager:
    """Main orchestrator for BLE communication, emotion recognition, and face detection"""
    
    def __init__(self):
        self.device_name = config.communication.ble.device_name
        self.device_address = config.communication.ble.device_address or "80:F1:B2:6D:DC:26"
        self.refresh_time = config.communication.ble.refresh_time or 2
        
        self.client: Optional[BleakClient] = None
        self.mode = "default"

        self._last_connection_attempt = 0
        self._reconnect_delay = 5  # seconds between retry attempts
        
        self.video_emotion_recognizer = VideoEmotionRecognizer()
        self.face_detector = FaceDetector()

        # Audio setup
        self.audio_input = AudioInput() 
        self.audio_emotion_recognizer = AudioEmotionRecognizer()
        self.audio_emotion_recognizer.set_audio_input(self.audio_input)
        
        self.audio_input.start()
        
        self.face_detector.set_callbacks(
            on_start=self._on_face_detected,
            on_end=self._on_face_lost,
            on_face_found=self._on_face_update
        )

        self.emotion_fusion = EmotionFusion()
        
        self.is_running = False
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        
        self.ble_enabled = True
    
    def _on_face_detected(self):
        self.set_mode("conversation")
    
    def _on_face_lost(self):
        self.set_mode("default")

    def _on_face_update(self, frame: np.ndarray, faces: list):
        """Called at high frequency by FaceDetector"""
        if self.mode != "conversation" or len(faces) == 0:
            return
            
        try:
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            self.video_emotion_recognizer.queue_frame_for_analysis(face_roi)
            
        except Exception as e:
            logger.warning(f"Error in _on_face_update: {e}")
    
    def _on_disconnect(self, client):
        """Called automatically on disconnection"""
        if self.client is not None:
            logger.warning(f"Disconnected from {self.device_name}")
            self.client = None

    async def scan_and_connect(self) -> bool:
        """
        Simplified BLE connection.
        Returns True if connected, False otherwise.
        """
        # Avoid rapid retry attempts
        now = time.time()
        if now - self._last_connection_attempt < self._reconnect_delay:
            return False
        
        self._last_connection_attempt = now

        if not self.device_address:
            logger.error("BLE MAC address not defined in config")
            return False

        # Local variable to avoid race conditions
        client = None

        try:
            # Clean up old connection if exists
            if self.client is not None:
                old_client = self.client
                self.client = None
                try:
                    if old_client.is_connected:
                        await old_client.disconnect()
                    await asyncio.sleep(0.5)
                except Exception as e:
                    logger.debug(f"Previous connection cleanup: {e}")

            # Create new client
            logger.info(f"Attempting BLE connection to {self.device_address}...")
            client = BleakClient(
                self.device_address,
                timeout=20.0,
                disconnected_callback=self._on_disconnect
            )

            await client.connect()
            
            if not client.is_connected:
                logger.warning("BLE connection rejected immediately")
                return False
            
            # Wait for GATT services to be ready (critical on Raspberry Pi)
            logger.debug("Waiting for GATT stabilization...")
            await asyncio.sleep(3.0)

            if not client.is_connected:
                logger.warning("BLE connection lost during GATT initialization")
                return False

            # Verify services are available
            try:
                services = client.services
                if not services:
                    logger.warning("No GATT services available")
                    await client.disconnect()
                    return False
                
                service_list = list(services)
                logger.info(f"GATT services available: {len(service_list)} service(s)")
                
                # Check if our target service exists
                service_found = False
                for service in service_list:
                    logger.debug(f"  - Service: {service.uuid}")
                    if service.uuid.lower() == SERVICE_UUID.lower():
                        service_found = True
                        logger.info(f"Target service found: {SERVICE_UUID}")
                
                if not service_found:
                    logger.warning(f"Service {SERVICE_UUID} not found on device")
                
            except Exception as e:
                logger.error(f"Error reading services: {e}")
                await client.disconnect()
                return False

            logger.info(f"Connected to {self.device_name} ({self.device_address})")
            
            # Assign client ONLY if everything succeeded
            self.client = client
            
            await self._initialize_connection()
            return True

        except asyncio.TimeoutError:
            logger.error("BLE connection timeout (20s)")
            if client and client.is_connected:
                try:
                    await client.disconnect()
                except:
                    pass
            return False
        except Exception as e:
            logger.error(f"BLE connection error: {type(e).__name__}: {e}")
            if client and client.is_connected:
                try:
                    await client.disconnect()
                except:
                    pass
            return False

    async def _initialize_connection(self):
        """Initialization sequence after successful connection"""
        # Extra stabilization delay (4s to be safe)
        logger.info("Stabilizing BLE link (4s)...")
        await asyncio.sleep(4.0)
        
        logger.info("[1/3] Sending time...")
        try:
            await self.send_time()
            logger.info("[1/3] Time sent successfully")
        except Exception as e:
            logger.error(f"[1/3] FAILED sending time: {e}")
        
        await asyncio.sleep(1.0)
        
        logger.info("[2/3] Sending date...")
        try:
            await self.send_date()
            logger.info("[2/3] Date sent successfully")
        except Exception as e:
            logger.error(f"[2/3] FAILED sending date: {e}")
        
        await asyncio.sleep(1.0)
        
        logger.info("[3/3] Sending initial mode...")
        try:
            await self._async_send_mode(self.mode)
            logger.info("[3/3] Mode sent successfully")
        except Exception as e:
            logger.error(f"[3/3] FAILED sending mode: {e}")
        
        logger.info("Initialization sequence complete!")
    
    async def send_time(self):
        if not self.client or not self.client.is_connected: 
            return
        try:
            now = datetime.now()
            # Strict format: HH:MM:SS (8 characters)
            time_str = f"{now.hour:02}:{now.minute:02}:{now.second:02}"
            if len(time_str) != 8:
                time_str = time_str[:8]
            
            logger.debug(f"Writing Time characteristic: '{time_str}'")
            await self.client.write_gatt_char(TIME_CHARACTERISTIC_UUID, time_str.encode(), response=True)
            logger.info(f"Time sent: {time_str}")
        except Exception as e: 
            logger.error(f"Error sending time: {e}")
            raise e

    async def send_date(self):
        if not self.client or not self.client.is_connected: 
            return
        try:
            now = datetime.now()
            # Strict format: DD/MM/YYYY (10 characters)
            date_str = f"{now.day:02}/{now.month:02}/{now.year:04}"
            if len(date_str) != 10:
                date_str = date_str[:10]
                
            logger.debug(f"Writing Date characteristic: '{date_str}'")
            await self.client.write_gatt_char(DATE_CHARACTERISTIC_UUID, date_str.encode(), response=True)
            logger.info(f"Date sent: {date_str}")
        except Exception as e: 
            logger.error(f"Error sending date: {e}")
            raise e
    
    async def send_emotion(self, emotion_id: int):
        if not self.client or not self.client.is_connected or self.mode != "conversation": 
            return
        try:
            await self.client.write_gatt_char(EMOTION_CHARACTERISTIC_UUID, emotion_id.to_bytes(1, byteorder='little'))
            logger.info(f"Emotion sent (ID): {emotion_id}")
        except Exception as e: 
            logger.error(f"Error sending emotion: {e}")
            raise e
    
    def set_mode(self, mode: str):
        """Changes mode (sync) and schedules BLE send if enabled"""
        if mode not in ["conversation", "default"]: 
            logger.warning(f"Invalid mode: {mode}")
            return
        
        self.mode = mode
        logger.info(f"Mode changed: {mode}")

        if self.ble_enabled and self.loop and self.loop.is_running():
            logger.debug("Scheduling BLE mode send...")
            asyncio.run_coroutine_threadsafe(self._async_send_mode(mode), self.loop)

    async def _async_send_mode(self, mode: str):
        """Async part for sending mode via BLE"""
        mode_id = 1 if mode == "conversation" else 0
        try:
            if self.client and self.client.is_connected:
                await self.client.write_gatt_char(MODE_CHARACTERISTIC_UUID, mode_id.to_bytes(1, byteorder='little'))
                logger.info(f"Mode sent via BLE: {mode} (ID: {mode_id})")
        except Exception as e:
            logger.error(f"Error sending BLE mode: {e}")

    def get_current_fused_emotion(self) -> dict:
        """Gets current predictions (Audio + Video) and returns fusion"""
        visual_emotion_predictions = self.video_emotion_recognizer.get_current_prediction()
        audio_emotion_predictions = self.audio_emotion_recognizer.get_current_prediction()
        is_silent = self.audio_emotion_recognizer.get_is_silent()
        
        return self.emotion_fusion.fuse(audio_emotion_predictions, visual_emotion_predictions, ignore_audio=is_silent)

    async def send_confidence(self, confidence: float):
        if not self.client or not self.client.is_connected or self.mode != "conversation": 
            return
        try:
            # Convert 0.0-1.0 to 0-100 (int)
            confidence_percent = int(confidence * 100)
            confidence_percent = max(0, min(100, confidence_percent))
            
            await self.client.write_gatt_char(CONFIDENCE_CHARACTERISTIC_UUID, confidence_percent.to_bytes(1, byteorder='little'))
            logger.info(f"Confidence sent: {confidence_percent}%")
        except Exception as e: 
            logger.error(f"Error sending confidence: {e}")
            
    async def emotion_loop(self):
        """Sends emotions via BLE every 2 seconds"""
        while self.is_running:
            if self.mode == "conversation" and self.client and self.client.is_connected:
                try:
                    fused_emotion = self.get_current_fused_emotion()
                    
                    emotion_id = int(fused_emotion['dominant_id'])
                    await self.send_emotion(emotion_id)
                    
                    confidence = float(fused_emotion['confidence'])
                    await self.send_confidence(confidence)
                    
                except Exception as e:
                    logger.error(f"Error sending emotion/confidence: {e}")
            await asyncio.sleep(2)
            
    async def start(self):
        """Starts BLE manager (BLE loop only)"""
        self.is_running = True
        self.loop = asyncio.get_event_loop()
        
        while self.is_running:
            # Check connection state
            if self.client is None or not self.client.is_connected:
                success = await self.scan_and_connect()
                if success:
                    logger.info("BLE connection established")
                else:
                    await asyncio.sleep(self._reconnect_delay)
            else:
                await asyncio.sleep(1)

    async def start_without_BLE(self):
        """Starts an empty asyncio loop for callbacks when BLE is disabled"""
        self.is_running = True
        self.ble_enabled = False
        self.loop = asyncio.get_event_loop()
        logger.info("BLE mode disabled. Application running (AI analysis + Web)")
        
        while self.is_running:
            await asyncio.sleep(1)
            
    async def stop(self):
        """Clean shutdown of BLE manager"""
        logger.info("Stopping BLE manager...")
        self.is_running = False
        
        if self.client is not None:
            try:
                if self.client.is_connected:
                    await self.client.disconnect()
                    logger.info("BLE disconnection successful")
            except Exception as e:
                logger.error(f"Error during disconnection: {e}")
            finally:
                self.client = None