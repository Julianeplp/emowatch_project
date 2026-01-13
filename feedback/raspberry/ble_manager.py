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

# UUIDs depuis la config
SERVICE_UUID = config.communication.ble.service_uuid
MODE_CHARACTERISTIC_UUID = config.communication.ble.mode_characteristic_uuid
EMOTION_CHARACTERISTIC_UUID = config.communication.ble.emotion_characteristic_uuid
TIME_CHARACTERISTIC_UUID = config.communication.ble.time_characteristic_uuid
DATE_CHARACTERISTIC_UUID = config.communication.ble.date_characteristic_uuid
CONFIDENCE_CHARACTERISTIC_UUID = config.communication.ble.confidence_characteristic_uuid

EMOTION_LABELS = ['neutral', 'happy', 'sad', 'angry', 'surprised', 'fearful', 'disgust']


class SmartwatchBLEManager:
    def __init__(self):
        # Valeurs par défaut depuis la config
        self.device_name = config.communication.ble.device_name
        
        self.client: Optional[BleakClient] = None
        self.device_address: Optional[str] = None
        self.mode = "default"

        self._connecting = False
        self._last_disconnect_time = 0
        self._reconnect_cooldown = 5 # seconds
        
        self.video_emotion_recognizer = VideoEmotionRecognizer()
        self.face_detector = FaceDetector()

        # --- Audio ---
        self.audio_input = AudioInput() 
        self.audio_emotion_recognizer = AudioEmotionRecognizer()
        self.audio_emotion_recognizer.set_audio_input(self.audio_input)
        
        self.audio_input.start()
        # -------------
        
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
        """
        Callback non-bloquant. Appelé à haute fréquence par FaceDetector.
        """        
        if self.mode != "conversation" or len(faces) == 0:
            return
            
        try:
            (x, y, w, h) = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            self.video_emotion_recognizer.queue_frame_for_analysis(face_roi)
            
        except Exception as e:
            logger.warning(f"Erreur dans _on_face_update: {e}")
    
    def _on_disconnect(self, client):
        logger.warning(f"Déconnecté de {self.device_name}")
        self._last_disconnect_time = time.time()
        # On ne met PAS self.client à None ici immédiatement pour éviter des race conditions,
        # mais on s'assurera de le recréer à la prochaine connexion.

    async def scan_and_connect(self) -> bool:
        if self._connecting:
            logger.debug("Connexion déjà en cours, skip")
            return False

        # Cooldown après déconnexion (indispensable sur Pi)
        cooldown_remaining = self._reconnect_cooldown - (time.time() - self._last_disconnect_time)
        if cooldown_remaining > 0:
            logger.debug(f"Cooldown actif ({cooldown_remaining:.1f}s restantes)")
            return False

        self._connecting = True

        try:
            # Scanner uniquement si on n'a pas d'adresse
            if not self.device_address:
                logger.info(f"[1/5] Scan BLE pour '{self.device_name}'...")
                device = await BleakScanner.find_device_by_filter(
                    lambda d, ad: d.name and self.device_name in d.name,
                    timeout=8.0  # Timeout plus long pour Pi
                )
                if not device:
                    logger.warning("❌ Montre non trouvée lors du scan")
                    return False

                self.device_address = device.address
                logger.info(f"✓ Montre trouvée: {device.name} ({device.address})")
            else:
                logger.info(f"[1/5] Utilisation adresse en cache: {self.device_address}")

            # Toujours recréer le client pour éviter les états zombies
            logger.info("[2/5] Nettoyage client BLE précédent...")
            if self.client:
                try:
                    await self.client.disconnect()
                    logger.debug("  Ancien client déconnecté")
                except Exception as e:
                    logger.debug(f"  Erreur déconnexion ancien client (ignorée): {e}")
                self.client = None

            logger.info(f"[3/5] Création nouveau BleakClient (timeout=30s)...")
            self.client = BleakClient(
                self.device_address,
                timeout=30.0,  # Timeout très long pour Raspberry Pi
                disconnected_callback=self._on_disconnect
            )

            # Connexion
            logger.info("[4/5] Tentative connexion BLE...")
            try:
                await self.client.connect()
                logger.info("  ✓ connect() terminé sans erreur")
            except Exception as conn_err:
                logger.error(f"  ❌ ÉCHEC connect(): {type(conn_err).__name__}: {conn_err}")
                raise
            
            # Vérification immédiate
            if not self.client.is_connected:
                logger.error("  ❌ client.is_connected = False après connect()")
                await self.client.disconnect()
                return False
            
            logger.info("  ✓ client.is_connected = True")
            
            # Délai pour découverte GATT (critique sur Raspberry Pi)
            logger.info("[5/5] Attente découverte GATT (6s)...")
            await asyncio.sleep(6.0)

            # Re-vérification après le sleep
            if not self.client.is_connected:
                logger.error("  ❌ Déconnexion pendant l'attente GATT")
                await self.client.disconnect()
                return False

            # Vérif services (non bloquant)
            if not self.client.services:
                logger.warning("  ⚠ Services GATT pas encore découverts (peut arriver sur Pi)")
            else:
                logger.info(f"  ✓ Services GATT OK ({len(self.client.services)} services)")

            logger.info("═══ CONNEXION BLE RÉUSSIE ═══")
            await self._initialize_connection()
            return True

        except Exception as e:
            logger.error(f"❌ EXCEPTION durant scan_and_connect: {type(e).__name__}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            try:
                if self.client:
                    await self.client.disconnect()
            except:
                pass
            return False

        finally:
            self._connecting = False
            logger.debug("_connecting = False")

    async def _initialize_connection(self):
        """Séquence d'initialisation après connexion réussie."""
        # Augmentation du délai de stabilisation (4s pour être vraiment sûr)
        logger.info("Stabilisation du lien BLE (4s)...")
        await asyncio.sleep(4.0)
        
        logger.info("[1/3] Envoi de l'heure...")
        try:
            await self.send_time()
            logger.info("[1/3] ✓ Heure envoyée avec succès")
        except Exception as e:
            logger.error(f"[1/3] ✗ ECHEC envoi heure: {e}")
            # On continue quand même
        
        await asyncio.sleep(1.0)
        
        logger.info("[2/3] Envoi de la date...")
        try:
            await self.send_date()
            logger.info("[2/3] ✓ Date envoyée avec succès")
        except Exception as e:
            logger.error(f"[2/3] ✗ ECHEC envoi date: {e}")
        
        await asyncio.sleep(1.0)
        
        logger.info("[3/3] Envoi du mode initial...")
        try:
            await self._async_send_mode(self.mode)
            logger.info("[3/3] ✓ Mode envoyé avec succès")
        except Exception as e:
            logger.error(f"[3/3] ✗ ECHEC envoi mode: {e}")
        
        logger.info("Séquence d'initialisation terminée!")
    
    async def send_time(self):
        if not self.client or not self.client.is_connected: return
        try:
            now = datetime.now()
            # Format strict: HH:MM:SS (8 caractères)
            time_str = f"{now.hour:02}:{now.minute:02}:{now.second:02}"
            if len(time_str) != 8:
                # Fallback de sécurité si jamais
                time_str = time_str[:8]
            
            logger.debug(f"Ecriture caractéristique Time: '{time_str}'")
            await self.client.write_gatt_char(TIME_CHARACTERISTIC_UUID, time_str.encode(), response=True)
            logger.info(f"Heure envoyée: {time_str}")
        except Exception as e: 
            logger.error(f"Erreur d'envoi de l'heure: {e}")
            raise e

    async def send_date(self):
        if not self.client or not self.client.is_connected: return
        try:
            now = datetime.now()
            # Format strict: DD/MM/YYYY (10 caractères)
            date_str = f"{now.day:02}/{now.month:02}/{now.year:04}"
            if len(date_str) != 10:
                # Fallback de sécurité
                date_str = date_str[:10]
                
            logger.debug(f"Ecriture caractéristique Date: '{date_str}'")
            await self.client.write_gatt_char(DATE_CHARACTERISTIC_UUID, date_str.encode(), response=True)
            logger.info(f"Date envoyée: {date_str}")
        except Exception as e: 
            logger.error(f"Erreur d'envoi de la date: {e}")
            raise e
    
    async def send_emotion(self, emotion_id: int):
        if not self.client or not self.client.is_connected or self.mode != "conversation": return
        try:
            await self.client.write_gatt_char(EMOTION_CHARACTERISTIC_UUID, emotion_id.to_bytes(1, byteorder='little'))
            logger.info(f"Émotion envoyée (ID): {emotion_id}")
        except Exception as e: 
            logger.error(f"Erreur d'envoi de l'émotion: {e}")
            raise e
    
    def set_mode(self, mode: str):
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

    def get_current_fused_emotion(self) -> dict:
        """
        Récupère les prédictions courantes (Audio + Vidéo) et retourne la fusion.
        """
        # 1. Emotion Visuelle
        visual_emotion_predictions = self.video_emotion_recognizer.get_current_prediction()
        
        # 2. Emotion Audio
        audio_emotion_predictions = self.audio_emotion_recognizer.get_current_prediction()
        is_silent = self.audio_emotion_recognizer.get_is_silent()
        
        # Fusion des émotions
        return self.emotion_fusion.fuse(audio_emotion_predictions, visual_emotion_predictions, ignore_audio=is_silent)

    async def send_confidence(self, confidence: float):
        if not self.client or not self.client.is_connected or self.mode != "conversation": return
        try:
            # Conversion 0.0-1.0 -> 0-100 (int)
            confidence_percent = int(confidence * 100)
            confidence_percent = max(0, min(100, confidence_percent)) # Clamp 0-100
            
            await self.client.write_gatt_char(CONFIDENCE_CHARACTERISTIC_UUID, confidence_percent.to_bytes(1, byteorder='little'))
            logger.info(f"Confiance envoyée: {confidence_percent}%")
        except Exception as e: 
            logger.error(f"Erreur d'envoi de la confiance: {e}")
            # On ne raise pas forcément ici pour ne pas casser la boucle principale
            
    # TODO: le delay d'envoie doit être configurable
    async def emotion_loop(self):
        """Boucle pour envoyer les émotions (BLE) toutes les 2 secondes"""
        while self.is_running:
            if self.mode == "conversation" and self.client and self.client.is_connected:
                try:
                    fused_emotion = self.get_current_fused_emotion()
                    
                    # Envoi de l'émotion fusionnée en int
                    emotion_id = int(fused_emotion['dominant_id'])
                    await self.send_emotion(emotion_id)
                    
                    # Envoi de la confiance
                    confidence = float(fused_emotion['confidence'])
                    await self.send_confidence(confidence)
                    
                except Exception as e:
                    logger.error(f"Erreur d'envoi de l'émotion/confiance: {e}")
            await asyncio.sleep(2)
            
    async def start(self):
        """Démarre le gestionnaire BLE (uniquement la boucle BLE)."""
        self.is_running = True
        self.loop = asyncio.get_event_loop()
        
        while self.is_running:
            # On vérifie si self.client existe ET s'il est connecté
            if self.client is None or not self.client.is_connected:
                logger.info("Tentative de connexion BLE...")
                await self.scan_and_connect()
                await asyncio.sleep(2)
            else:
                await asyncio.sleep(1)

    async def start_without_BLE(self):
        """Démarre une boucle asyncio 'vide' pour les callbacks si BLE est désactivé."""
        self.is_running = True
        self.ble_enabled = False # Confirme que le BLE est désactivé
        self.loop = asyncio.get_event_loop()
        logger.info("Mode BLE désactivé. L'application tourne (analyse IA + Web).")
        
        while self.is_running:
            await asyncio.sleep(1) # Garde la boucle asyncio en vie
            
    async def stop(self):
        """Arrête le gestionnaire BLE."""
        self.is_running = False
        # Note: audio_input.stop() est maintenant géré dans main.py après l'arrêt des threads d'inférence
        if self.client and self.client.is_connected:
            await self.client.disconnect()
            logger.info("Déconnecté")