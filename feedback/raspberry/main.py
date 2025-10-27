import asyncio
from bleak import BleakClient, BleakScanner
from datetime import datetime
from typing import Optional
import logging
import time
import threading
import cv2  # OpenCV pour la détection de visage

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# UUIDs pour les services et caractéristiques BLE
# À adapter selon votre configuration ESP32
SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
MODE_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a7"
EMOTION_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
TIME_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26b1"
DATE_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26b2"
# REQUEST_CHARACTERISTIC_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26b3"

class FaceDetector:
    """Détecteur de visage pour activer/désactiver le mode conversation"""
    
    def __init__(self, detection_time: float = 3.0, absence_time: float = 5.0, camera_index: int = 0):
        self.detection_time = detection_time
        self.absence_time = absence_time
        self.camera_index = camera_index
        
        # Charger le classificateur Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.cap: Optional[cv2.VideoCapture] = None # Capture vidéo
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        
        # Callbacks
        self.on_conversation_start = None
        self.on_conversation_end = None
        
        # État de détection
        self.face_detected = False
        self.face_first_detected_time: Optional[float] = None
        self.face_last_seen_time: Optional[float] = None
        self.in_conversation = False
    
    def set_callbacks(self, on_start=None, on_end=None):
        """Définir les callbacks pour les changements de mode"""
        self.on_conversation_start = on_start
        self.on_conversation_end = on_end
    
    def start(self):
        """Démarre la détection de visage"""
        if self.is_running:
            logger.warning("La détection est déjà en cours")
            return
        
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            logger.error(f"Impossible d'ouvrir la caméra {self.camera_index}")
            return
        
        self.is_running = True
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        logger.info("Détection de visage démarrée")
    
    def stop(self):
        """Arrête la détection de visage"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        logger.info("Détection de visage arrêtée")
    
    def _detection_loop(self):
        """Boucle principale de détection"""
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning("Impossible de lire l'image de la caméra")
                time.sleep(0.1)
                continue
            
            # Convertir en niveaux de gris
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Détecter les visages
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            current_time = time.time()
            
            # Visage détecté
            if len(faces) > 0:
                self.face_last_seen_time = current_time
                
                if not self.face_detected:
                    self.face_detected = True
                    self.face_first_detected_time = current_time
                    logger.info("Visage détecté")
                
                # Vérifier si le visage est présent depuis assez longtemps
                if self.face_first_detected_time:
                    detection_duration = current_time - self.face_first_detected_time
                    
                    if detection_duration >= self.detection_time and not self.in_conversation:
                        self.in_conversation = True
                        logger.info(f"Mode conversation activé (visage détecté pendant {detection_duration:.1f}s)")
                        if self.on_conversation_start:
                            try:
                                self.on_conversation_start()
                            except Exception as e:
                                logger.error(f"Erreur dans callback: {e}")
            
            # Aucun visage détecté
            else:
                if self.face_detected:
                    if self.face_last_seen_time:
                        absence_duration = current_time - self.face_last_seen_time
                        
                        if absence_duration >= self.absence_time and self.in_conversation:
                            self.in_conversation = False
                            logger.info(f"Mode conversation désactivé (absence de {absence_duration:.1f}s)")
                            if self.on_conversation_end:
                                try:
                                    self.on_conversation_end()
                                except Exception as e:
                                    logger.error(f"Erreur dans callback: {e}")
                            
                            self.face_detected = False
                            self.face_first_detected_time = None
            
            time.sleep(0.1)

class EmotionRecognizer:
    """Simulateur de reconnaissance d'émotion - à remplacer par votre modèle IA"""
    
    def __init__(self):
        self.emotions = ["happy", "sad", "neutral", "angry", "surprised"]
        self.current_emotion = "neutral"
    
    def recognize_emotion(self) -> str:
        """
        Remplacez cette méthode par votre modèle d'IA réel.
        Exemple: analyse audio, vidéo, ou texte
        """
        # TODO: Implémenter votre modèle d'IA ici
        # Par exemple avec TensorFlow, PyTorch, ou un API
        return self.current_emotion
    
    def set_emotion(self, emotion: str):
        """Pour tester manuellement"""
        if emotion in self.emotions:
            self.current_emotion = emotion

class SmartwatchBLEManager:
    def __init__(self, device_name: str = "EmotionWatch"):
        self.device_name = device_name
        self.client: Optional[BleakClient] = None
        self.device_address: Optional[str] = None
        self.mode = "default"  # "default" ou "conversation"
        self.emotion_recognizer = EmotionRecognizer()
        self.is_running = False
        self.loop: Optional[asyncio.AbstractEventLoop] = None

                # Détecteur de visage
        self.face_detector = FaceDetector(detection_time=3.0, absence_time=5.0)
        self.face_detector.set_callbacks(
            on_start=self._on_face_detected,
            on_end=self._on_face_lost
        )
    
    def _on_face_detected(self):
        """Callback quand un visage est détecté pendant 3 secondes"""
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.set_mode("conversation"), self.loop)
    
    def _on_face_lost(self):
        """Callback quand le visage disparaît pendant 5 secondes"""
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.set_mode("default"), self.loop)
        
    async def scan_and_connect(self) -> bool:
        """Recherche et connexion à la smartwatch"""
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
            
            # Connexion
            self.client = BleakClient(self.device_address)
            await self.client.connect()
            logger.info("Connecté à la smartwatch!")
            
            # Envoyer l'heure immédiatement après connexion
            await self.send_time()
            await self.send_date()
            await self.set_mode(self.mode)  # Envoyer le mode actuel
            
            return True
            
        except Exception as e:
            logger.error(f"Erreur de connexion: {e}")
            return False
    
    async def send_time(self):
        """Envoie l'heure à la smartwatch"""
        if not self.client or not self.client.is_connected:
            logger.warning("Non connecté, impossible d'envoyer l'heure")
            return
        
        try:
            now = datetime.now()
            time_str = f"{now.hour:02}:{now.minute:02}:{now.second:02}"
            await self.client.write_gatt_char(TIME_CHARACTERISTIC_UUID, time_str.encode())
            logger.info(f"Heure envoyée: {time_str}")
            
        except Exception as e:
            logger.error(f"Erreur d'envoi de l'heure: {e}")

    async def send_date(self):
        """Envoie la date à la smartwatch"""
        if not self.client or not self.client.is_connected:
            logger.warning("Non connecté, impossible d'envoyer la date")
            return
        
        try:
            now = datetime.now()
            date_str = f"{now.day:02}/{now.month:02}/{now.year:04}"
            await self.client.write_gatt_char(DATE_CHARACTERISTIC_UUID, date_str.encode())
            logger.info(f"Date envoyée: {date_str}")
            
        except Exception as e:
            logger.error(f"Erreur d'envoi de la date: {e}")
    
    async def send_emotion(self, emotion_id: int):
        """Envoie une émotion à la smartwatch"""
        if not self.client or not self.client.is_connected:
            logger.warning("Non connecté, impossible d'envoyer l'émotion")
            return
        
        if self.mode != "conversation":
            logger.debug("Mode default, émotions désactivées")
            return
        
        try:
            await self.client.write_gatt_char(EMOTION_CHARACTERISTIC_UUID, emotion_id.to_bytes(1, byteorder='little'))
            logger.info(f"Émotion envoyée: {emotion_id}")
            
        except Exception as e:
            logger.error(f"Erreur d'envoi de l'émotion: {e}")
    
    async def set_mode(self, mode: str):
        """Change le mode (conversation ou default)"""
        if mode not in ["conversation", "default"]:
            logger.warning(f"Mode invalide: {mode}")
            return
        
        self.mode = mode
        logger.info(f"Mode changé: {mode}")
        
        try:
            if self.client and self.client.is_connected:
                mode_id = 1 if mode == "conversation" else 0
                await self.client.write_gatt_char(MODE_CHARACTERISTIC_UUID, mode_id.to_bytes(1, byteorder='little'))
        except Exception as e:
            logger.error(f"Erreur d'envoi du mode: {e}")
    
    # async def handle_request(self, sender, data: bytearray):
    #     """Gère les demandes de la smartwatch"""
    #     try:
    #         request = data.decode()
    #         logger.info(f"Requête reçue: {request}")
            
    #         if request == "TIME":
    #             await self.send_time_and_date()
    #         elif request == "EMOTION":
    #             if self.mode == "conversation":
    #                 emotion = self.emotion_recognizer.recognize_emotion()
    #                 await self.send_emotion(emotion)
                    
    #     except Exception as e:
    #         logger.error(f"Erreur de traitement de requête: {e}")
    
    async def emotion_loop(self):
        """Boucle pour envoyer les émotions périodiquement en mode conversation"""
        while self.is_running:
            if self.mode == "conversation" and self.client and self.client.is_connected:
                emotion = self.emotion_recognizer.recognize_emotion()
                await self.send_emotion(emotion)
            
            await asyncio.sleep(2)  # Envoyer toutes les 2 secondes

    async def start(self):
        """Démarre le gestionnaire BLE"""
        self.is_running = True

        # Récupérer la boucle d'événements actuelle
        self.loop = asyncio.get_event_loop()
  
        # Démarrer la détection de visage
        self.face_detector.start()  

        while self.is_running:
            if not self.client or not self.client.is_connected:
                logger.info("Tentative de connexion...")
                connected = await self.scan_and_connect()

                if not connected:
                    logger.warning("Réessai dans 5 secondes...")
                    await asyncio.sleep(5)
                    continue

                # if connected:
                #     # S'abonner aux notifications
                #     try:
                #         await self.client.start_notify(REQUEST_CHARACTERISTIC_UUID, self.handle_request)
                #         logger.info("Abonné aux notifications")
                #     except Exception as e:
                #         logger.error(f"Erreur d'abonnement: {e}")
                # else:
                #     logger.warning("Réessai dans 5 secondes...")
                #     await asyncio.sleep(5)
                #     continue
      
            # Boucle principale
            await asyncio.sleep(1)
            
    async def stop(self):
        """Arrête le gestionnaire BLE"""
        self.is_running = False
        if self.client and self.client.is_connected:
            await self.client.disconnect()
            logger.info("Déconnecté")

async def main():
    """Fonction principale"""
    manager = SmartwatchBLEManager("EmotionWatch")
    
    # Démarrer la boucle d'émotions en parallèle
    emotion_task = asyncio.create_task(manager.emotion_loop())
    
    try:
        await manager.start()
    except KeyboardInterrupt:
        logger.info("Arrêt demandé...")
    finally:
        await manager.stop()
        emotion_task.cancel()

if __name__ == "__main__":
    # Exemple d'utilisation
    asyncio.run(main())
    
    # Pour tester les commandes interactives, utilisez:
    """
    manager = SmartwatchBLEManager()
    asyncio.run(manager.start())
    
    # Dans un autre terminal ou script:
    asyncio.run(manager.set_mode("conversation"))
    manager.emotion_recognizer.set_emotion("happy")
    """