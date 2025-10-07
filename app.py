"""
Real-Time ID Number Detection Web Application
Provides a web interface for real-time ID number detection using camera feed
"""

from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import os
import cv2
import base64
import threading
import time
from datetime import datetime
from main import IDNumberDetector

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Initialize SocketIO
socketio = SocketIO(app, cors_allowed_origins="*")

# Create necessary directories
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# Initialize the ID detector
detector = IDNumberDetector()

# Global variables for real-time detection
camera = None
is_detecting = False
detection_thread = None
detected_ids = []  # Store all detected IDs

# Performance optimization variables
frame_skip_counter = 0
FRAME_SKIP_RATE = 3  # Process every 3rd frame for detection
DETECTION_INTERVAL = 0.5  # Minimum time between detections (seconds)
last_detection_time = 0


def start_camera():
    """Initialize camera for real-time detection"""
    global camera
    try:
        camera = cv2.VideoCapture(0)
        # Optimize camera settings for better performance
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size to minimize lag
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        return camera.isOpened()
    except Exception as e:
        print(f"Error starting camera: {e}")
        return False

def stop_camera():
    """Stop camera and release resources"""
    global camera, is_detecting
    is_detecting = False
    if camera:
        camera.release()
        camera = None

def real_time_detection():
    """Real-time detection loop"""
    global is_detecting, camera, detected_ids
    
    while is_detecting and camera:
        try:
            ret, frame = camera.read()
            if not ret:
                continue
            
            # Process frame for detection
            detections, _ = detector.detect_id_regions_from_frame(frame)
            
            # Extract text from detections
            current_detections = []
            for detection in detections:
                bbox = detection['bbox']
                confidence = detection['confidence']
                
                # Extract text from the detected region
                extracted_text = detector.extract_id_text(frame, bbox)
                
                if extracted_text and detector.validate_id_text(extracted_text):
                    detection_data = {
                        'id': len(detected_ids) + 1,
                        'text': extracted_text,
                        'confidence': confidence,
                        'timestamp': datetime.now().isoformat(),
                        'bbox': bbox
                    }
                    
                    # Check if this ID is new (avoid duplicates)
                    is_new = True
                    for existing_id in detected_ids:
                        if existing_id['text'] == extracted_text:
                            is_new = False
                            break
                    
                    if is_new:
                        detected_ids.append(detection_data)
                        current_detections.append(detection_data)
            
            # Encode frame for transmission
            _, buffer = cv2.imencode('.jpg', frame)
            frame_data = base64.b64encode(buffer).decode('utf-8')
            
            # Emit frame and detections to all connected clients
            socketio.emit('frame_data', {
                'frame': frame_data,
                'detections': current_detections,
                'total_detected': len(detected_ids)
            })
            
            time.sleep(0.1)  # Control frame rate
            
        except Exception as e:
            print(f"Error in real-time detection: {e}")
            break

# WebSocket event handlers
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('connected', {'message': 'Connected to real-time detection'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

@socketio.on('start_detection')
def handle_start_detection():
    """Start real-time detection"""
    global is_detecting, detection_thread, camera
    
    if not is_detecting:
        if start_camera():
            is_detecting = True
            detection_thread = threading.Thread(target=real_time_detection)
            detection_thread.daemon = True
            detection_thread.start()
            emit('detection_started', {'message': 'Real-time detection started'})
        else:
            emit('detection_error', {'message': 'Failed to start camera'})

@socketio.on('stop_detection')
def handle_stop_detection():
    """Stop real-time detection"""
    global is_detecting
    is_detecting = False
    stop_camera()
    emit('detection_stopped', {'message': 'Real-time detection stopped'})

@socketio.on('get_detected_ids')
def handle_get_detected_ids():
    """Send all detected IDs to client"""
    emit('detected_ids_data', {'ids': detected_ids})

@socketio.on('clear_detected_ids')
def handle_clear_detected_ids():
    """Clear all detected IDs"""
    global detected_ids
    detected_ids = []
    emit('detected_ids_cleared', {'message': 'All detected IDs cleared'})

@app.route('/')
def index():
    """Main page with real-time detection interface"""
    return render_template('index.html')





if __name__ == '__main__':
    print("Starting ID Number Detection Web Application...")
    print("Open your browser and go to: http://localhost:5000")
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
