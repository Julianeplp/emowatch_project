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
        self.device_address = config.communication.ble.device_address or "80:F1:B2:6D:DC:26"
        self.refresh_time = config.communication.ble.refresh_time or 2
        
        self.client: Optional[BleakClient] = None
        self.mode = "default"

        self._last_connection_attempt = 0
        self._reconnect_delay = 5  # secondes entre chaque tentative
        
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
        """Callback appelé automatiquement lors d'une déconnexion."""
        if self.client is not None:
            logger.warning(f"Déconnecté de {self.device_name}")
            self.client = None

    async def scan_and_connect(self) -> bool:
        """
        Version simplifiée de la connexion BLE.
        Retourne True si connecté, False sinon.
        """
        # Éviter les tentatives trop rapprochées
        now = time.time()
        if now - self._last_connection_attempt < self._reconnect_delay:
            return False
        
        self._last_connection_attempt = now

        # Vérifier que l'adresse est définie
        if not self.device_address:
            logger.error("Adresse MAC BLE non définie dans la config")
            return False

        # Variable locale pour éviter les race conditions
        client = None

        try:
            # Nettoyer l'ancienne connexion si elle existe
            if self.client is not None:
                old_client = self.client
                self.client = None  # Libérer immédiatement la référence
                try:
                    if old_client.is_connected:
                        await old_client.disconnect()
                    await asyncio.sleep(0.5)
                except Exception as e:
                    logger.debug(f"Nettoyage connexion précédente: {e}")

            # Créer un nouveau client
            logger.info(f"Tentative de connexion BLE vers {self.device_address}...")
            client = BleakClient(
                self.device_address,
                timeout=20.0,
                disconnected_callback=self._on_disconnect
            )

            # Tenter la connexion
            await client.connect()
            
            # Vérification immédiate
            if not client.is_connected:
                logger.warning("Connexion BLE refusée immédiatement")
                return False
            
            # Attendre que les services GATT soient prêts (critique sur Raspberry Pi)
            logger.debug("Attente de la stabilisation GATT...")
            await asyncio.sleep(3.0)

            # Re-vérifier après le délai
            if not client.is_connected:
                logger.warning("Connexion BLE perdue pendant l'initialisation GATT")
                return False

            # Vérifier que les services sont disponibles
            try:
                services = client.services
                if not services:
                    logger.warning("Aucun service GATT disponible")
                    await client.disconnect()
                    return False
                
                # Compter les services
                service_list = list(services)
                logger.info(f"✓ Services GATT disponibles: {len(service_list)} service(s)")
                
                # Vérifier si notre service existe
                service_found = False
                for service in service_list:
                    logger.debug(f"  - Service: {service.uuid}")
                    if service.uuid.lower() == SERVICE_UUID.lower():
                        service_found = True
                        logger.info(f"✓ Service cible trouvé: {SERVICE_UUID}")
                
                if not service_found:
                    logger.warning(f"Service {SERVICE_UUID} non trouvé sur l'appareil")
                
            except Exception as e:
                logger.error(f"Erreur lors de la lecture des services: {e}")
                await client.disconnect()
                return False

            logger.info(f"✓ Connecté à {self.device_name} ({self.device_address})")
            
            # Assigner le client SEULEMENT si tout a réussi
            self.client = client
            
            # Initialiser les caractéristiques
            await self._initialize_connection()
            return True

        except asyncio.TimeoutError:
            logger.error("Timeout lors de la connexion BLE (20s)")
            if client and client.is_connected:
                try:
                    await client.disconnect()
                except:
                    pass
            return False
        except Exception as e:
            logger.error(f"Erreur de connexion BLE: {type(e).__name__}: {e}")
            if client and client.is_connected:
                try:
                    await client.disconnect()
                except:
                    pass
            return False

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
            # Vérifier l'état de la connexion
            if self.client is None or not self.client.is_connected:
                success = await self.scan_and_connect()
                if success:
                    logger.info("Connexion BLE établie")
                else:
                    # Attendre avant la prochaine tentative
                    await asyncio.sleep(self._reconnect_delay)
            else:
                # Connexion active, attendre un peu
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
        """Arrête proprement le gestionnaire BLE."""
        logger.info("Arrêt du gestionnaire BLE...")
        self.is_running = False
        
        # Déconnecter proprement
        if self.client is not None:
            try:
                if self.client.is_connected:
                    await self.client.disconnect()
                    logger.info("Déconnexion BLE réussie")
            except Exception as e:
                logger.error(f"Erreur lors de la déconnexion: {e}")
            finally:
                self.client = None
