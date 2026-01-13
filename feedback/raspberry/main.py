import asyncio
import logging
import threading

from ble_manager import SmartwatchBLEManager
from web_server import start_web_server

from config_loader import config

# Configuration du logging principal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENABLE_BLE = config.communication.ble.enabled
ENABLE_WEB_SERVER = config.web_server.enabled

async def main():
    """Fonction principale asynchrone"""
    
    # 1. Créer l'instance principale du manager
    manager = SmartwatchBLEManager()
    
    # 2. Démarrer le serveur web dans un thread séparé si activé
    if ENABLE_WEB_SERVER :
        web_thread = threading.Thread(
            target=start_web_server,
            args=(manager,),
            daemon=True
        )
        web_thread.start()
    
    # 3. Démarrer les threads d'inférence d'émotion (non-bloquant)
    manager.video_emotion_recognizer.start_inference_loop()
    manager.audio_emotion_recognizer.start_inference_loop()
    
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
    
    except BaseException as e:
        logger.critical(f"ERREUR CRITIQUE NON GÉRÉE: {e}", exc_info=True)

    
    finally:
        logger.info("Arrêt des services...")
        
        # Arrêter les threads dans l'ordre inverse
        manager.face_detector.stop()
        manager.video_emotion_recognizer.stop_inference_loop()
        manager.audio_emotion_recognizer.stop_inference_loop()
        
        # Arrêter l'audio input APRÈS les inférences
        manager.audio_input.stop()
        
        if ENABLE_BLE and emotion_task:
            logger.info("Arrêt des tâches BLE...")
            emotion_task.cancel()
            await manager.stop()
            
        logger.info("Application arrêtée.")

if __name__ == "__main__":
    asyncio.run(main())