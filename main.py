import asyncio
import logging
import threading

from ble_manager import SmartwatchBLEManager
from web_server import start_web_server

from config_loader import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENABLE_BLE = config.communication.ble.enabled
ENABLE_WEB_SERVER = config.web_server.enabled

async def main():
    
    manager = SmartwatchBLEManager()
    
    # Launch web server in background if enabled
    if ENABLE_WEB_SERVER:
        web_thread = threading.Thread(
            target=start_web_server,
            args=(manager,),
            daemon=True
        )
        web_thread.start()
    
    # Start emotion inference threads
    manager.video_emotion_recognizer.start_inference_loop()
    manager.audio_emotion_recognizer.start_inference_loop()
    
    # Start face detection
    manager.face_detector.start()
    
    emotion_task = None
    
    try:
        if ENABLE_BLE:
            logger.info("BLE mode enabled, starting Bluetooth services")
            emotion_task = asyncio.create_task(manager.emotion_loop())
            await manager.start()
        else:
            # Keep asyncio alive without BLE
            await manager.start_without_BLE()

    except KeyboardInterrupt:
        logger.info("Shutdown requested...")
    
    except BaseException as e:
        logger.critical(f"Critical error: {e}", exc_info=True)
    
    finally:
        logger.info("Stopping services...")
        
        # Clean shutdown in reverse order
        manager.face_detector.stop()
        manager.video_emotion_recognizer.stop_inference_loop()
        manager.audio_emotion_recognizer.stop_inference_loop()
        manager.audio_input.stop()
        
        if ENABLE_BLE and emotion_task:
            logger.info("Stopping BLE tasks...")
            emotion_task.cancel()
            await manager.stop()
            
        logger.info("Application stopped")

if __name__ == "__main__":
    asyncio.run(main())