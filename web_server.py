from flask import Flask, render_template, Response, jsonify
import logging
import cv2
import time
import queue
import json

# On importe le *type* du manager, pas l'instance
from ble_manager import SmartwatchBLEManager
from config_loader import config

logger = logging.getLogger(__name__)

def generate_video_frames(manager: SmartwatchBLEManager):
    """Générateur pour le flux vidéo."""
    # Variables pour le throttling de l'affichage émotion
    last_fusion_time = 0
    fusion_interval = 0.5 # 1.5 secondes entre chaque mise à jour de l'émotion affichée
    
    # Valeurs par défaut
    emotion_label = "neutral"
    confidence = 0.0
    audio_label = "N/A"
    video_label = "N/A"
        
    while True:
        time.sleep(0.033) # ~30 images/seconde
        
        frame_to_send = None
        # On accède au FaceDetector *via* le manager
        face_detector = manager.face_detector
        
        with face_detector.frame_lock:
            if face_detector.output_frame is None:
                continue
            
            frame_to_send = face_detector.output_frame.copy()
            faces = face_detector.last_detected_faces
            
            # --- Mise à jour intelligente des émotions (Throttling) ---
            current_time = time.time()
            if current_time - last_fusion_time > fusion_interval:
                # Utilisation de la fusion
                fused_result = manager.get_current_fused_emotion()
                emotion_label = fused_result['dominant_emotion']
                confidence = fused_result['confidence']
                
                # Debug info
                audio_label = manager.audio_emotion_recognizer.get_current_emotion_label()
                video_label = manager.video_emotion_recognizer.get_current_emotion_label()
                
                last_fusion_time = current_time
            
            display_text = f"FUSED: {emotion_label} ({confidence:.2f})"
            debug_text = f"A: {audio_label} | V: {video_label}"
        
        # --- Dessiner sur l'image ---
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                cv2.rectangle(frame_to_send, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame_to_send, 
                    display_text, 
                    (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2
                )
                cv2.putText(
                    frame_to_send, 
                    debug_text, 
                    (x, y + h + 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (255, 255, 0), 1
                )
        
        # --- Encoder en JPEG ---
        (flag, encoded_image) = cv2.imencode(".jpg", frame_to_send)
        if not flag:
            continue
        
        # --- Envoyer l'image au format multipart ---
        try:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encoded_image) + b'\r\n')
        except (BrokenPipeError, ConnectionResetError):
            break

def generate_audio(manager: SmartwatchBLEManager):
    """Générateur pour le flux audio (WAV streaming)."""
    # En-tête WAV fictif ou streaming brut ?
    # Pour simplifier, on envoie souvent du PCM brut ou un header WAV répété.
    # Mais les navigateurs préfèrent souvent un seul header WAV au début puis des data.
    
    audio_input = manager.audio_input
    if not audio_input:
        return

    q = audio_input.subscribe()
    
    # WAV Header (16kHz, 16bit, Mono)
    # C'est un header "infini" (length=0xFFFFFFFF) ou juste on stream sans header si le client supporte
    # On va tenter d'envoyer un header WAV standard au début
    
    sample_rate = 16000
    channels = 1
    bits_per_sample = 16
    
    # Petit header WAV manuel
    header = b'RIFF' + b'\xff\xff\xff\xff' + b'WAVEfmt ' + b'\x10\x00\x00\x00' + \
             b'\x01\x00' + b'\x01\x00' + \
             (sample_rate).to_bytes(4, 'little') + \
             (sample_rate * channels * bits_per_sample // 8).to_bytes(4, 'little') + \
             (channels * bits_per_sample // 8).to_bytes(2, 'little') + \
             (bits_per_sample).to_bytes(2, 'little') + \
             b'data' + b'\xff\xff\xff\xff'
             
    yield header
    
    try:
        while True:
            try:
                # Récupère un chunk (bytes)
                chunk = q.get(timeout=1.0)
                yield chunk
            except queue.Empty:
                continue
            except (BrokenPipeError, ConnectionResetError):
                break
    finally:
        audio_input.unsubscribe(q)

def generate_audio_raw(manager: SmartwatchBLEManager):
    """Générateur pour le flux audio RAW (PCM sans header)."""
    audio_input = manager.audio_input
    if not audio_input:
        return

    q = audio_input.subscribe()
    logger.info("[Web] Nouvel abonné audio RAW")
    try:
        while True:
            try:
                # Récupère un chunk (bytes)
                chunk = q.get(timeout=1.0)
                # logger.debug(f"[Web] Envoi chunk audio ({len(chunk)} bytes)")
                yield chunk
            except queue.Empty:
                continue
            except (BrokenPipeError, ConnectionResetError):
                logger.info("[Web] Abonné audio RAW déconnecté")
                break
    finally:
        audio_input.unsubscribe(q)

def create_app(manager_instance: SmartwatchBLEManager):
    """Crée l'application Flask et définit les routes."""
    app = Flask(__name__)
    
    # Désactiver le logging verbeux de Flask
    log_flask = logging.getLogger('werkzeug')
    log_flask.setLevel(logging.ERROR)
    
    @app.route('/')
    def index():
        """Route pour la page d'accueil."""
        return render_template('index.html')

    @app.route('/video_feed')
    def video_feed():
        """Route pour le flux vidéo."""
        return Response(
            generate_video_frames(manager_instance),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )

    @app.route('/audio_feed')
    def audio_feed():
        """Route pour le flux audio."""
        return Response(
            generate_audio(manager_instance),
            mimetype='audio/wav'
        )

    @app.route('/audio_raw')
    def audio_raw():
        """Route pour le flux audio RAW."""
        return Response(
            generate_audio_raw(manager_instance),
            mimetype='application/octet-stream'
        )
    
    @app.route('/api/emotion_status')
    def emotion_status():
        """Route pour obtenir le statut actuel des émotions (JSON)."""
        try:
            fused_emotion = manager_instance.get_current_fused_emotion()
            
            # Récupération des émotions individuelles
            audio_label = manager_instance.audio_emotion_recognizer.get_current_emotion_label()
            video_label = manager_instance.video_emotion_recognizer.get_current_emotion_label()
            is_silent = manager_instance.audio_emotion_recognizer.get_is_silent()
            
            # Statut BLE
            ble_connected = (manager_instance.client is not None and 
                           manager_instance.client.is_connected if manager_instance.client else False)
            
            status = {
                'fused': {
                    'emotion': fused_emotion['dominant_emotion'],
                    'confidence': float(fused_emotion['confidence']),
                    'emotion_id': int(fused_emotion['dominant_id'])
                },
                'audio': {
                    'emotion': audio_label,
                    'silent': is_silent
                },
                'video': {
                    'emotion': video_label
                },
                'ble': {
                    'connected': ble_connected,
                    'mode': manager_instance.mode
                },
                'timestamp': time.time()
            }
            
            return jsonify(status)
        except Exception as e:
            logger.error(f"Erreur dans emotion_status: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/emotion_stream')
    def emotion_stream():
        """Route pour le streaming temps réel des émotions via Server-Sent Events."""
        def generate():
            """Générateur SSE pour les émotions."""
            try:
                while True:
                    try:
                        fused_emotion = manager_instance.get_current_fused_emotion()
                        
                        # Récupération des données
                        audio_label = manager_instance.audio_emotion_recognizer.get_current_emotion_label()
                        video_label = manager_instance.video_emotion_recognizer.get_current_emotion_label()
                        is_silent = manager_instance.audio_emotion_recognizer.get_is_silent()
                        
                        ble_connected = (manager_instance.client is not None and 
                                       manager_instance.client.is_connected if manager_instance.client else False)
                        
                        data = {
                            'fused': {
                                'emotion': fused_emotion['dominant_emotion'],
                                'confidence': float(fused_emotion['confidence']),
                                'emotion_id': int(fused_emotion['dominant_id'])
                            },
                            'audio': {
                                'emotion': audio_label,
                                'silent': is_silent
                            },
                            'video': {
                                'emotion': video_label
                            },
                            'ble': {
                                'connected': ble_connected,
                                'mode': manager_instance.mode
                            },
                            'timestamp': time.time()
                        }
                        
                        # Format SSE
                        yield f"data: {json.dumps(data)}\n\n"
                        
                        time.sleep(0.5)  # Mise à jour toutes les 500ms
                        
                    except Exception as e:
                        logger.error(f"Erreur dans le générateur SSE: {e}")
                        time.sleep(1)
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                logger.info("Client SSE déconnecté")
        
        return Response(
            generate(),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no'
            }
        )
    
    return app

def start_web_server(manager_instance: SmartwatchBLEManager):
    """Lance le serveur Flask dans un thread séparé."""
    app = create_app(manager_instance)
    logger.info(f"Démarrage du serveur web sur http://{config.web_server.host}:{config.web_server.port}")
    app.run(host=config.web_server.host, port=config.web_server.port, debug=False, use_reloader=False)