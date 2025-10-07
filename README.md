# Real-Time ID Number Detection System

A web-based application that uses computer vision and OCR to detect and extract ID numbers from live camera feed in real-time.

## Features

- **Real-Time Detection**: Live camera feed with continuous ID number detection
- **Live Table Display**: Real-time table showing all detected IDs with confidence scores
- **WebSocket Communication**: Real-time data streaming between frontend and backend
- **Duplicate Prevention**: Smart logic to avoid duplicate ID entries
- **Export Functionality**: Export detected IDs to CSV format
- **Responsive Design**: Works on desktop and mobile devices

## Requirements

- Python 3.7+
- Webcam/Camera access
- Modern web browser with WebSocket support

## Installation

1. **Clone or download the project files**

2. **Install Python dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the application**:

   ```bash
   python app.py
   ```

2. **Open your browser** and go to: `http://localhost:5000`

3. **Start real-time detection**:

   - Click "Start Camera Detection" button
   - Allow camera access when prompted
   - View live camera feed and detection results

4. **Monitor detections**:

   - Watch the detection table update in real-time
   - View confidence scores and timestamps
   - Use "Clear All" to reset the detection table
   - Use "Export CSV" to download detected IDs

5. **Stop detection**:
   - Click "Stop Detection" when finished

## Technical Details

### Backend Components

- **Flask**: Web framework
- **Flask-SocketIO**: WebSocket support for real-time communication
- **OpenCV**: Camera capture and frame processing
- **YOLO**: Object detection for ID regions
- **EasyOCR & PaddleOCR**: Text extraction from detected regions
- **Threading**: Separate thread for continuous detection processing

### Frontend Components

- **Socket.IO Client**: Real-time communication with backend
- **Live Video Display**: Base64 encoded frame streaming
- **Dynamic Table**: Real-time table updates
- **Responsive Design**: Mobile-friendly interface

### Detection Pipeline

1. **Frame Capture**: Continuous camera frame capture
2. **YOLO Detection**: Identify potential ID regions
3. **OCR Processing**: Extract text from detected regions
4. **Validation**: Verify extracted text is a valid ID
5. **Duplicate Check**: Prevent duplicate entries
6. **Real-time Update**: Stream results to frontend

## Configuration

### Camera Settings

- Resolution: 640x480 pixels
- Frame Rate: 30 FPS
- Buffer Size: 1 frame (minimal lag)

### Detection Settings

- Frame Skip Rate: Process every 3rd frame
- Detection Interval: Minimum 0.5 seconds between detections
- Confidence Threshold: Configurable in the code

## File Structure

```
number detection/
├── app.py                 # Main Flask application
├── main.py               # ID detection logic
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Web interface
├── static/               # Static assets
└── yolov8n.pt           # YOLO model file
```

## Troubleshooting

### Camera Issues

- **Permission Denied**: Ensure camera permissions are granted in your browser
- **Camera in Use**: Close other applications using the camera
- **No Camera Found**: Check if camera is properly connected

### Detection Issues

- **No Detections**: Ensure good lighting and clear ID visibility
- **Poor Accuracy**: Adjust camera angle and distance from ID
- **Slow Performance**: Close other applications to free up resources

### WebSocket Issues

- **Connection Failed**: Check if port 5000 is available
- **Disconnected**: Refresh the page to reconnect
- **Browser Compatibility**: Use modern browsers (Chrome, Firefox, Safari, Edge)

## Performance Tips

- **Optimal Lighting**: Ensure good lighting for better detection
- **Stable Camera**: Keep camera steady for consistent results
- **Clear IDs**: Use high-contrast, clear ID documents
- **System Resources**: Close unnecessary applications for better performance

## Data Export

Detected IDs can be exported to CSV format with the following columns:

- ID: Unique detection number
- Detected Text: Extracted ID text
- Confidence: Detection confidence percentage
- Timestamp: When the ID was detected
- Bounding Box: Position coordinates

## Security Notes

- **Local Network**: Application runs on localhost by default
- **Camera Access**: Camera is only accessed when detection is active
- **Data Storage**: Detected IDs are stored in memory (not persistent)
- **No External Calls**: All processing happens locally

## Use Cases

- Document processing and ID verification
- Access control systems
- Automated data entry
- Quality control in production lines
- Research and analysis
