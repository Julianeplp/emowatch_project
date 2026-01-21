from flask import Flask, render_template, Response, jsonify
import logging
import cv2
import time
import queue
import json

# Import the manager type, not the instance
from ble_manager import SmartwatchBLEManager
from config_loader import config

logger = logging.getLogger(__name__)

def generate_video_frames(manager: SmartwatchBLEManager):
    """
    Generator for video stream with emotion overlay.
    Yields JPEG frames in multipart format for browser streaming.
    """
    # Throttling variables for emotion display updates
    last_fusion_time = 0
    fusion_interval = 0.5  # Wait 0.5 seconds between emotion updates
    
    # Default values
    emotion_label = "neutral"
    confidence = 0.0
    audio_label = "N/A"
    video_label = "N/A"
        
    while True:
        time.sleep(0.033)  # Target ~30 fps
        
        frame_to_send = None
        # Access FaceDetector through the manager
        face_detector = manager.face_detector
        
        with face_detector.frame_lock:
            if face_detector.output_frame is None:
                continue
            
            frame_to_send = face_detector.output_frame.copy()
            faces = face_detector.last_detected_faces
            
            # Update emotions with throttling to avoid flicker
            current_time = time.time()
            if current_time - last_fusion_time > fusion_interval:
                # Get fused emotion result
                fused_result = manager.get_current_fused_emotion()
                emotion_label = fused_result['dominant_emotion']
                confidence = fused_result['confidence']
                
                # Debug info from individual recognizers
                audio_label = manager.audio_emotion_recognizer.get_current_emotion_label()
                video_label = manager.video_emotion_recognizer.get_current_emotion_label()
                
                last_fusion_time = current_time
            
            display_text = f"FUSED: {emotion_label} ({confidence:.2f})"
            debug_text = f"A: {audio_label} | V: {video_label}"
        
        # Draw bounding boxes and text on frame
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                # Green rectangle around face
                cv2.rectangle(frame_to_send, (x, y), (x + w, y + h), (0, 255, 0), 2)
                # Fused emotion above face
                cv2.putText(
                    frame_to_send, 
                    display_text, 
                    (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, (0, 255, 0), 2
                )
                # Individual emotions below face
                cv2.putText(
                    frame_to_send, 
                    debug_text, 
                    (x, y + h + 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (255, 255, 0), 1
                )
        
        # Encode frame as JPEG
        (flag, encoded_image) = cv2.imencode(".jpg", frame_to_send)
        if not flag:
            continue
        
        # Send frame in multipart format
        try:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encoded_image) + b'\r\n')
        except (BrokenPipeError, ConnectionResetError):
            break

def generate_audio(manager: SmartwatchBLEManager):
    """
    Generator for audio stream in WAV format.
    Sends WAV header followed by PCM data chunks.
    """
    audio_input = manager.audio_input
    if not audio_input:
        return

    q = audio_input.subscribe()
    
    # WAV header for 16kHz, 16-bit, mono
    sample_rate = 16000
    channels = 1
    bits_per_sample = 16
    
    # Build WAV header with infinite length markers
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
                # Get audio chunk from queue
                chunk = q.get(timeout=1.0)
                yield chunk
            except queue.Empty:
                continue
            except (BrokenPipeError, ConnectionResetError):
                break
    finally:
        audio_input.unsubscribe(q)

def generate_audio_raw(manager: SmartwatchBLEManager):
    """
    Generator for raw audio stream (PCM without WAV header).
    Used for custom audio processing on client side.
    """
    audio_input = manager.audio_input
    if not audio_input:
        return

    q = audio_input.subscribe()
    logger.info("[Web] New raw audio subscriber")
    try:
        while True:
            try:
                # Get audio chunk from queue
                chunk = q.get(timeout=1.0)
                yield chunk
            except queue.Empty:
                continue
            except (BrokenPipeError, ConnectionResetError):
                logger.info("[Web] Raw audio subscriber disconnected")
                break
    finally:
        audio_input.unsubscribe(q)

def create_app(manager_instance: SmartwatchBLEManager):
    """
    Creates Flask application and defines routes.
    Takes manager instance to access emotion recognition system.
    """
    app = Flask(__name__)
    
    # Disable verbose Flask logging
    log_flask = logging.getLogger('werkzeug')
    log_flask.setLevel(logging.ERROR)
    
    @app.route('/')
    def index():
        """Serve main HTML page"""
        return render_template('index.html')

    @app.route('/video_feed')
    def video_feed():
        """Stream video with emotion overlay"""
        return Response(
            generate_video_frames(manager_instance),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )

    @app.route('/audio_feed')
    def audio_feed():
        """Stream audio in WAV format"""
        return Response(
            generate_audio(manager_instance),
            mimetype='audio/wav'
        )

    @app.route('/audio_raw')
    def audio_raw():
        """Stream raw PCM audio data"""
        return Response(
            generate_audio_raw(manager_instance),
            mimetype='application/octet-stream'
        )
    
    @app.route('/api/emotion_status')
    def emotion_status():
        """Get current emotion status as JSON snapshot"""
        try:
            fused_emotion = manager_instance.get_current_fused_emotion()
            
            # Get individual emotion recognizer results
            audio_label = manager_instance.audio_emotion_recognizer.get_current_emotion_label()
            video_label = manager_instance.video_emotion_recognizer.get_current_emotion_label()
            is_silent = manager_instance.audio_emotion_recognizer.get_is_silent()
            
            # BLE connection status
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
            logger.error(f"Error in emotion_status: {e}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/emotion_stream')
    def emotion_stream():
        """
        Real-time emotion streaming via Server-Sent Events.
        Pushes updates every 500ms to connected clients.
        """
        def generate():
            """SSE generator for emotion data"""
            try:
                while True:
                    try:
                        fused_emotion = manager_instance.get_current_fused_emotion()
                        
                        # Collect data from all sources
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
                        
                        # SSE format: data: {json}\n\n
                        yield f"data: {json.dumps(data)}\n\n"
                        
                        time.sleep(0.5)  # Update every 500ms
                        
                    except Exception as e:
                        logger.error(f"Error in SSE generator: {e}")
                        time.sleep(1)
            except (BrokenPipeError, ConnectionResetError, GeneratorExit):
                logger.info("SSE client disconnected")
        
        return Response(
            generate(),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no'  # Disable nginx buffering
            }
        )
    
    return app

def start_web_server(manager_instance: SmartwatchBLEManager):
    """Start Flask server in a separate thread"""
    app = create_app(manager_instance)
    logger.info(f"Starting web server on http://{config.web_server.host}:{config.web_server.port}")
    app.run(host=config.web_server.host, port=config.web_server.port, debug=False, use_reloader=False)