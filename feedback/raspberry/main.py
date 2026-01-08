import asyncio
import logging
import threading

from ble_manager import SmartwatchBLEManager
from web_server import start_web_server
from video_server import VideoServer

from config_loader import config

# Configuration du logging principal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENABLE_BLE = config.communication.ble.enabled

async def main():
    """Fonction principale asynchrone"""
    
    # 0. Démarrer le serveur vidéo (pour le flux entrant du DAQ)
    video_server = VideoServer()
    video_server.start()
    
    # 1. Créer l'instance principale du manager
    manager = SmartwatchBLEManager(
        device_name="EmotionWatch",
        model_path=config.emotion_recognition.model_path,
        dummy_mode=config.emotion_recognition.dummy_mode,
        video_server=video_server,
        camera_index=config.face_detection.camera_index # Utiliser le flux vidéo réseau
    )
    
    # 2. Démarrer le serveur web dans un thread séparé
    web_thread = threading.Thread(
        target=start_web_server,
        args=(manager,),
        daemon=True
    )
    web_thread.start()
    
    # 3. Démarrer le thread d'inférence d'émotion (non-bloquant)
    manager.emotion_recognizer.start_inference_loop()
    
    # 4. Démarrer le thread de détection de visage (non-bloquant)
    manager.face_detector.start()
    
    # 5. Préparer les tâches BLE (si activées)
    emotion_task = None
    
    try:
        if ENABLE_BLE:
            logger.info("Mode BLE activé. Démarrage des services Bluetooth.")
            # Démarrer la boucle d'envoi d'émotions (BLE)
            emotion_task = asyncio.create_task(manager.emotion_loop()) #TODO: on devrait pouvoir configurer le delay d'envoi
            
            # Démarrer la boucle principale du manager (connexion BLE)
            await manager.start()
        
        else:
            # Cela garde la boucle asyncio en vie pour les callbacks
            await manager.start_without_BLE()

    except KeyboardInterrupt:
        logger.info("Arrêt demandé par l'utilisateur...")
    
    finally:
        logger.info("Arrêt des services...")
        
        # Arrêter les threads dans l'ordre inverse
        manager.face_detector.stop()
        manager.emotion_recognizer.stop_inference_loop()
        video_server.stop()
        
        if ENABLE_BLE and emotion_task:
            logger.info("Arrêt des tâches BLE...")
            emotion_task.cancel()
            await manager.stop()
            
        logger.info("Application arrêtée.")

if __name__ == "__main__":
    asyncio.run(main())