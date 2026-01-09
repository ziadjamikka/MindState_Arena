# Fatigue Detection System

An advanced real-time fatigue and drowsiness detection system based on scientific research and medical standards. The system monitors six key indicators to provide early warning of dangerous fatigue states.

## Overview

This system uses computer vision and facial landmark detection to monitor driver/user alertness in real-time. It analyzes multiple physiological indicators and provides immediate audio-visual alerts when dangerous conditions are detected.

## Key Features

### Six Monitored Indicators

1. **Microsleep Detection (PERCLOS)**
   - Monitors prolonged eye closure
   - Warning: Eye closed > 0.5 seconds
   - Emergency: Eye closed > 1.5 seconds
   - Highest priority indicator

2. **Abnormal Blink Rate**
   - Normal range: 12-20 blinks per minute
   - Low rate (< 8/min): Eye strain, excessive focus
   - High rate (> 30/min): Severe fatigue
   - Early fatigue prediction

3. **Yawning Detection (MAR)**
   - Detects mouth opening patterns
   - Threshold: MAR > 0.6 for 2+ seconds
   - Indicates oxygen deficiency and mental fatigue

4. **Head Nodding**
   - Monitors head pitch angle
   - Alert when pitch > 25 degrees for 1+ second
   - Indicates loss of muscular control

5. **Gaze Distraction**
   - Tracks eye gaze direction
   - Alert when gaze leaves center zone for 2+ seconds
   - Monitors attention and focus

6. **Posture Monitoring**
   - Future feature (requires MediaPipe Pose)
   - Will detect body slump and poor posture

### Alert System

- **Audio Alerts**: Immediate sound warnings using system beep
  - Warning: 1000 Hz, 300ms duration
  - Emergency: 2000 Hz, 500ms duration
- **Visual Alerts**: Flashing banner with color-coded messages
- **Cooldown System**: 5-second interval between alerts to prevent spam

### System States

- **NORMAL**: All indicators within safe ranges
- **FATIGUED**: Multiple warning signs detected
- **EMERGENCY**: Critical condition requiring immediate action

## Technical Architecture

```
Camera Input (30 FPS)
    |
    v
MediaPipe Face Landmark Detection (468 points)
    |
    v
Feature Extraction Layer
    - EAR (Eye Aspect Ratio)
    - MAR (Mouth Aspect Ratio)
    - Head Pose (Pitch, Yaw, Roll)
    - Gaze Vector
    |
    v
Temporal Analysis Layer
    - Frame Counters
    - Time Windows
    - Event Timestamps
    |
    v
Cognitive State Inference Engine
    - Rule-based Logic
    - Priority System
    |
    v
Alert System
    - Audio Warnings
    - Visual Indicators
    |
    v
GUI Dashboard
    - Real-time Metrics
    - Status Display
```

## Requirements

- Python 3.8+
- OpenCV (cv2)
- MediaPipe
- NumPy
- Webcam

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/fatigue-detection-system.git
cd fatigue-detection-system
```

2. Install dependencies:
```bash
pip install opencv-python mediapipe numpy
```

3. Download the MediaPipe face landmark model:
```bash
curl -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

## Usage

Run the system:
```bash
python fatigue_detection_system.py
```

### Controls

- **Q**: Quit the application
- **R**: Reset statistics

### Best Practices

- Ensure good lighting conditions
- Position face clearly in front of camera
- Maintain 50-70 cm distance from screen
- Use clean background for better detection

## Configuration

Adjust sensitivity by modifying thresholds in the code:

```python
# Eye closure threshold (lower = more sensitive)
EAR_THRESHOLD = 0.20

# Yawning threshold (higher = less sensitive)
MAR_THRESHOLD = 0.6

# Microsleep detection frames
MICROSLEEP_FRAMES = 15  # 0.5s at 30fps
EMERGENCY_FRAMES = 45   # 1.5s at 30fps

# Blink rate thresholds (per minute)
BLINK_RATE_LOW = 8
BLINK_RATE_HIGH = 30

# Head pitch threshold (degrees)
HEAD_PITCH_THRESHOLD = 25

# Alert cooldown (seconds)
ALERT_COOLDOWN = 5.0
```

## Use Cases

### Driving Safety
- Real-time drowsiness detection
- Immediate driver alerts
- Accident prevention

### Study/Work Productivity
- Focus monitoring
- Break reminders
- Productivity optimization

### Health Monitoring
- Fatigue tracking
- Sleep pattern analysis
- Mental health assessment

## Scientific References

1. **Microsleep & PERCLOS**
   - Wierwille, W. W. (1994). "Overview of research on driver drowsiness"
   - [Research Paper](https://www.researchgate.net/publication/265976084)

2. **Eye Aspect Ratio (EAR)**
   - Soukupova, T., & Cech, J. (2016). "Real-Time Eye Blink Detection"
   - [Paper](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)

3. **Blink Rate & Cognitive Load**
   - [NIH Study](https://pubmed.ncbi.nlm.nih.gov/15501555/)

4. **Yawning Detection**
   - [IEEE Paper](https://ieeexplore.ieee.org/document/7013978)

5. **Head Pose Estimation**
   - [LearnOpenCV Guide](https://learnopencv.com/head-pose-estimation-using-opencv-and-dlib/)

## Project Structure

```
fatigue-detection-system/
├── fatigue_detection_system.py    # Main application
├── face_landmarker.task            # MediaPipe model file
├── README.md                       # This file
└── .gitignore                      # Git ignore file
```

## Performance

- **Frame Rate**: 30 FPS
- **Detection Latency**: < 100ms
- **CPU Usage**: Moderate (depends on hardware)
- **Memory Usage**: ~200-300 MB

## Limitations

- Requires good lighting conditions
- Single face detection only
- Glasses may affect accuracy
- Requires frontal face view
- No posture detection (yet)

## Future Enhancements

- MediaPipe Pose integration for posture monitoring
- Multi-user support
- Data logging and analytics
- Daily/weekly reports
- Mobile app integration
- Machine learning for personalization
- Cloud synchronization

## Troubleshooting

### Camera Not Working
Try changing camera index:
```python
cap = cv2.VideoCapture(1)  # Instead of 0
```

### Sound Not Working
- Ensure system sound is enabled
- Run as Administrator (Windows)
- Check winsound module installation

### Inaccurate Detection
- Improve lighting conditions
- Adjust distance from camera
- Modify threshold values
- Ensure face is clearly visible

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Disclaimer

This system is designed for assistance and alerting purposes only. It is not a substitute for:
- Medical consultation
- Adequate rest
- Safe driving practices
- Personal judgment

If you feel fatigued, stop and rest immediately.

## Acknowledgments

- MediaPipe team for facial landmark detection
- OpenCV community
- Scientific research papers cited above

## Contact

For questions and support, please open an issue on GitHub.

---

**Stay Alert, Stay Safe**
