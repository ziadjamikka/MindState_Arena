"""
MindState Arena - Advanced Fatigue Detection System
Based on scientific research and medical standards
"""

import cv2
import math
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import winsound
from collections import deque

# ==================== CONFIGURATION ====================

# Eye landmarks indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth landmarks indices (for yawning detection)
MOUTH_TOP = [13, 14]
MOUTH_BOTTOM = [17, 18]
MOUTH_LEFT = [61]
MOUTH_RIGHT = [291]

# Head pose landmarks
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291

# Thresholds (based on research)
EAR_THRESHOLD = 0.20  # Eye closure threshold
MAR_THRESHOLD = 0.6   # Mouth opening threshold for yawning
MICROSLEEP_FRAMES = 15  # 0.5s at 30fps
EMERGENCY_FRAMES = 45   # 1.5s at 30fps
HEAD_PITCH_THRESHOLD = 25  # degrees
GAZE_DISTRACTION_FRAMES = 60  # 2s at 30fps

# Blink rate thresholds (per minute)
BLINK_RATE_LOW = 8
BLINK_RATE_NORMAL_MIN = 12
BLINK_RATE_NORMAL_MAX = 20
BLINK_RATE_HIGH = 30

# ==================== GLOBAL STATE ====================

# Timing
START_TIME = time.time()
LAST_FRAME_TIME = time.time()

# Eye tracking
EYE_CLOSED_FRAMES = 0
TOTAL_BLINKS = 0
BLINK_TIMESTAMPS = deque(maxlen=100)

# Microsleep detection
MICROSLEEP_DURATION = 0.0
MICROSLEEP_COUNT = 0

# Yawning detection
YAWN_FRAMES = 0
YAWN_COUNT = 0
LAST_YAWN_TIME = 0

# Head nodding
HEAD_NODDING_COUNT = 0
HEAD_DOWN_FRAMES = 0

# Gaze distraction
GAZE_DISTRACTED_FRAMES = 0
DISTRACTION_COUNT = 0

# Alert system
LAST_ALERT_TIME = 0
ALERT_COOLDOWN = 5.0  # seconds
CURRENT_ALERT = None

# State
SYSTEM_STATE = "NORMAL"  # NORMAL, FATIGUED, EMERGENCY

# ==================== HELPER FUNCTIONS ====================

def euclidean(p1, p2):
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def eye_aspect_ratio(eye):
    """Calculate Eye Aspect Ratio (EAR)"""
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth_points):
    """Calculate Mouth Aspect Ratio (MAR) for yawning detection"""
    # Vertical distance
    A = euclidean(mouth_points[0], mouth_points[1])
    # Horizontal distance
    B = euclidean(mouth_points[2], mouth_points[3])
    mar = A / B if B > 0 else 0
    return mar

def calculate_head_pose(landmarks, w, h):
    """Calculate head pose angles (Pitch, Yaw, Roll)"""
    # Get 3D model points
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye corner
        (225.0, 170.0, -135.0),      # Right eye corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])
    
    # Get 2D image points
    image_points = np.array([
        (landmarks[NOSE_TIP].x * w, landmarks[NOSE_TIP].y * h),
        (landmarks[CHIN].x * w, landmarks[CHIN].y * h),
        (landmarks[LEFT_EYE_CORNER].x * w, landmarks[LEFT_EYE_CORNER].y * h),
        (landmarks[RIGHT_EYE_CORNER].x * w, landmarks[RIGHT_EYE_CORNER].y * h),
        (landmarks[LEFT_MOUTH].x * w, landmarks[LEFT_MOUTH].y * h),
        (landmarks[RIGHT_MOUTH].x * w, landmarks[RIGHT_MOUTH].y * h)
    ], dtype="double")
    
    # Camera internals
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    
    dist_coeffs = np.zeros((4, 1))
    
    # Solve PnP
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    # Convert rotation vector to angles
    rotation_mat, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = cv2.hconcat((rotation_mat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    
    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]
    
    return pitch, yaw, roll

def calculate_blink_rate():
    """Calculate blinks per minute"""
    current_time = time.time()
    # Count blinks in last 60 seconds
    recent_blinks = [t for t in BLINK_TIMESTAMPS if current_time - t < 60]
    return len(recent_blinks)

def play_alert_sound(alert_type="warning"):
    """Play alert sound"""
    try:
        if alert_type == "emergency":
            # High frequency beep
            winsound.Beep(2000, 500)
        else:
            # Normal frequency beep
            winsound.Beep(1000, 300)
    except:
        pass  # If sound fails, continue silently

def trigger_alert(alert_type, message):
    """Trigger alert with cooldown"""
    global LAST_ALERT_TIME, CURRENT_ALERT
    current_time = time.time()
    
    if current_time - LAST_ALERT_TIME > ALERT_COOLDOWN:
        CURRENT_ALERT = {"type": alert_type, "message": message, "time": current_time}
        play_alert_sound(alert_type)
        LAST_ALERT_TIME = current_time

# ==================== ANALYSIS FUNCTIONS ====================

def analyze_microsleep(ear_avg, frame_delta):
    """Detect microsleep and emergency situations"""
    global EYE_CLOSED_FRAMES, MICROSLEEP_DURATION, MICROSLEEP_COUNT, SYSTEM_STATE
    
    if ear_avg < EAR_THRESHOLD:
        EYE_CLOSED_FRAMES += 1
        MICROSLEEP_DURATION += frame_delta
        
        # Emergency: Eye closed > 1.5s
        if EYE_CLOSED_FRAMES >= EMERGENCY_FRAMES:
            SYSTEM_STATE = "EMERGENCY"
            trigger_alert("emergency", "EMERGENCY: MICROSLEEP DETECTED!")
            return "EMERGENCY"
        
        # Warning: Eye closed > 0.5s
        elif EYE_CLOSED_FRAMES >= MICROSLEEP_FRAMES:
            SYSTEM_STATE = "FATIGUED"
            trigger_alert("warning", "WARNING: Prolonged eye closure!")
            MICROSLEEP_COUNT += 1
            return "WARNING"
    else:
        EYE_CLOSED_FRAMES = 0
    
    return "NORMAL"

def analyze_blink_rate():
    """Analyze blink rate for fatigue detection"""
    blink_rate = calculate_blink_rate()
    
    if blink_rate < BLINK_RATE_LOW:
        trigger_alert("warning", "WARNING: Very low blink rate - Eye strain!")
        return "LOW_BLINK"
    elif blink_rate > BLINK_RATE_HIGH:
        trigger_alert("warning", "WARNING: High blink rate - Fatigue detected!")
        return "HIGH_BLINK"
    
    return "NORMAL"

def analyze_yawning(mar, frame_delta):
    """Detect yawning"""
    global YAWN_FRAMES, YAWN_COUNT, LAST_YAWN_TIME
    
    if mar > MAR_THRESHOLD:
        YAWN_FRAMES += 1
        
        # Yawn detected (2-4 seconds)
        if YAWN_FRAMES >= 60:  # 2 seconds at 30fps
            current_time = time.time()
            if current_time - LAST_YAWN_TIME > 10:  # Avoid duplicate counting
                YAWN_COUNT += 1
                LAST_YAWN_TIME = current_time
                trigger_alert("warning", "WARNING: Yawning detected - Take a break!")
                YAWN_FRAMES = 0
                return "YAWN"
    else:
        YAWN_FRAMES = 0
    
    return "NORMAL"

def analyze_head_nodding(pitch):
    """Detect head nodding"""
    global HEAD_DOWN_FRAMES, HEAD_NODDING_COUNT
    
    if pitch > HEAD_PITCH_THRESHOLD:
        HEAD_DOWN_FRAMES += 1
        
        # Head down for > 1 second
        if HEAD_DOWN_FRAMES >= 30:
            trigger_alert("warning", "WARNING: Head nodding detected!")
            HEAD_NODDING_COUNT += 1
            HEAD_DOWN_FRAMES = 0
            return "NODDING"
    else:
        HEAD_DOWN_FRAMES = 0
    
    return "NORMAL"

def analyze_gaze_distraction(landmarks, w, h):
    """Detect gaze distraction"""
    global GAZE_DISTRACTED_FRAMES, DISTRACTION_COUNT
    
    # Simple gaze estimation using eye center
    left_eye_center_x = sum([landmarks[i].x for i in LEFT_EYE]) / len(LEFT_EYE)
    right_eye_center_x = sum([landmarks[i].x for i in RIGHT_EYE]) / len(RIGHT_EYE)
    
    # Check if looking away from center (simplified)
    avg_x = (left_eye_center_x + right_eye_center_x) / 2
    
    # If eyes are too far from center (< 0.3 or > 0.7)
    if avg_x < 0.3 or avg_x > 0.7:
        GAZE_DISTRACTED_FRAMES += 1
        
        if GAZE_DISTRACTED_FRAMES >= GAZE_DISTRACTION_FRAMES:
            trigger_alert("warning", "WARNING: Gaze distraction detected!")
            DISTRACTION_COUNT += 1
            GAZE_DISTRACTED_FRAMES = 0
            return "DISTRACTED"
    else:
        GAZE_DISTRACTED_FRAMES = 0
    
    return "NORMAL"

def determine_system_state():
    """Determine overall system state"""
    global SYSTEM_STATE
    
    # Priority: Emergency > Fatigued > Normal
    if MICROSLEEP_COUNT > 0 or EYE_CLOSED_FRAMES >= EMERGENCY_FRAMES:
        SYSTEM_STATE = "EMERGENCY"
    elif (YAWN_COUNT >= 2 or HEAD_NODDING_COUNT >= 2 or 
          calculate_blink_rate() > BLINK_RATE_HIGH):
        SYSTEM_STATE = "FATIGUED"
    else:
        SYSTEM_STATE = "NORMAL"
    
    return SYSTEM_STATE

# ==================== GUI FUNCTIONS ====================

def draw_metric_panel(frame, x, y, w, h, title, value, status_color):
    """Draw a compact metric panel"""
    # Background
    cv2.rectangle(frame, (x, y), (x + w, y + h), (25, 25, 25), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), status_color, 2)
    
    # Title
    cv2.putText(frame, title, (x + 5, y + 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
    
    # Value
    cv2.putText(frame, value, (x + 5, y + 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def draw_alert_banner(frame, alert):
    """Draw compact alert banner"""
    if alert is None:
        return frame
    
    h, w, _ = frame.shape
    current_time = time.time()
    
    # Show alert for 3 seconds
    if current_time - alert["time"] < 3.0:
        alert_color = (0, 0, 255) if alert["type"] == "emergency" else (0, 100, 255)
        
        # Flashing effect
        if int(current_time * 2) % 2 == 0:
            # Compact banner at top
            banner_h = 60
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, banner_h), alert_color, -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
            
            cv2.rectangle(frame, (0, 0), (w, banner_h), alert_color, 3)
            
            # Icon
            if alert["type"] == "emergency":
                cv2.putText(frame, "!!!", (20, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            else:
                cv2.putText(frame, "!", (30, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            
            # Message
            cv2.putText(frame, alert["message"], (80, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return frame

def draw_dashboard(frame, ear_avg, mar, pitch, yaw, roll):
    """Draw compact professional dashboard"""
    h, w, _ = frame.shape
    
    # Compact panel (right side) - smaller width
    panel_x = w - 280
    panel_y = 10
    panel_w = 260
    panel_h = h - 20
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), 
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), 
                  (0, 200, 255), 2)
    
    # Compact Title
    cv2.putText(frame, "FATIGUE MONITOR", (panel_x + 45, panel_y + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # System State - Compact
    state_y = panel_y + 40
    state_color = {
        "NORMAL": (0, 255, 0),
        "FATIGUED": (0, 200, 255),
        "EMERGENCY": (0, 0, 255)
    }.get(SYSTEM_STATE, (255, 255, 255))
    
    cv2.rectangle(frame, (panel_x + 10, state_y), (panel_x + 250, state_y + 45), 
                  (30, 30, 30), -1)
    cv2.rectangle(frame, (panel_x + 10, state_y), (panel_x + 250, state_y + 45), 
                  state_color, 2)
    
    # Status indicator circle
    cv2.circle(frame, (panel_x + 30, state_y + 22), 8, state_color, -1)
    cv2.putText(frame, SYSTEM_STATE, (panel_x + 50, state_y + 28), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
    
    # Compact Metrics grid
    metrics_y = state_y + 60
    metric_h = 45
    metric_w = 115
    spacing = 10
    
    # Row 1: EAR and Blink Rate
    ear_color = (0, 255, 0) if ear_avg >= EAR_THRESHOLD else (0, 0, 255)
    frame = draw_metric_panel(frame, panel_x + 10, metrics_y, metric_w, metric_h,
                               "EAR", f"{ear_avg:.3f}", ear_color)
    
    blink_rate = calculate_blink_rate()
    blink_color = (0, 255, 0) if BLINK_RATE_NORMAL_MIN <= blink_rate <= BLINK_RATE_NORMAL_MAX else (0, 100, 255)
    frame = draw_metric_panel(frame, panel_x + 135, metrics_y, metric_w, metric_h,
                               "Blinks", f"{blink_rate}/m", blink_color)
    
    # Row 2: MAR and Yawn Count
    metrics_y += metric_h + spacing
    mar_color = (0, 255, 0) if mar < MAR_THRESHOLD else (0, 100, 255)
    frame = draw_metric_panel(frame, panel_x + 10, metrics_y, metric_w, metric_h,
                               "MAR", f"{mar:.3f}", mar_color)
    
    yawn_color = (0, 255, 0) if YAWN_COUNT < 2 else (0, 0, 255)
    frame = draw_metric_panel(frame, panel_x + 135, metrics_y, metric_w, metric_h,
                               "Yawns", f"{YAWN_COUNT}", yawn_color)
    
    # Row 3: Head Pose
    metrics_y += metric_h + spacing
    pitch_color = (0, 255, 0) if abs(pitch) < HEAD_PITCH_THRESHOLD else (0, 0, 255)
    frame = draw_metric_panel(frame, panel_x + 10, metrics_y, metric_w, metric_h,
                               "Pitch", f"{pitch:.1f}°", pitch_color)
    
    frame = draw_metric_panel(frame, panel_x + 135, metrics_y, metric_w, metric_h,
                               "Yaw", f"{yaw:.1f}°", (0, 200, 255))
    
    # Compact Statistics
    stats_y = metrics_y + metric_h + 20
    cv2.line(frame, (panel_x + 10, stats_y), (panel_x + 250, stats_y), (0, 200, 255), 1)
    
    stats_y += 20
    cv2.putText(frame, "STATS", (panel_x + 10, stats_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    stats_y += 20
    cv2.putText(frame, f"Blinks: {TOTAL_BLINKS}", (panel_x + 15, stats_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    stats_y += 18
    cv2.putText(frame, f"Microsleep: {MICROSLEEP_COUNT}", (panel_x + 15, stats_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    stats_y += 18
    cv2.putText(frame, f"Nodding: {HEAD_NODDING_COUNT}", (panel_x + 15, stats_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    stats_y += 18
    cv2.putText(frame, f"Distract: {DISTRACTION_COUNT}", (panel_x + 15, stats_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    
    # Compact Instructions at bottom
    inst_y = panel_y + panel_h - 15
    cv2.putText(frame, "Q:Quit | R:Reset", (panel_x + 60, inst_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    
    return frame

# ==================== MAIN SYSTEM ====================

def main():
    global TOTAL_BLINKS, EYE_CLOSED_FRAMES, LAST_FRAME_TIME
    global MICROSLEEP_COUNT, YAWN_COUNT, HEAD_NODDING_COUNT, DISTRACTION_COUNT
    
    # Initialize MediaPipe
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("=" * 60)
    print("MINDSTATE ARENA - FATIGUE DETECTION SYSTEM")
    print("=" * 60)
    print("System initialized. Monitoring started...")
    print("Press 'Q' to quit, 'R' to reset statistics")
    print("=" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Calculate frame delta
        current_time = time.time()
        frame_delta = current_time - LAST_FRAME_TIME
        LAST_FRAME_TIME = current_time
        
        # Process frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)
        
        if results.face_landmarks:
            h, w, _ = frame.shape
            face = results.face_landmarks[0]
            
            # Extract eye landmarks
            right_eye = [(face[i].x * w, face[i].y * h) for i in RIGHT_EYE]
            left_eye = [(face[i].x * w, face[i].y * h) for i in LEFT_EYE]
            
            # Calculate EAR
            right_ear = eye_aspect_ratio(right_eye)
            left_ear = eye_aspect_ratio(left_eye)
            ear_avg = (right_ear + left_ear) / 2.0
            
            # Blink detection
            if ear_avg < EAR_THRESHOLD:
                if EYE_CLOSED_FRAMES == 0:  # Start of blink
                    pass
            else:
                if EYE_CLOSED_FRAMES >= 3:  # End of blink
                    TOTAL_BLINKS += 1
                    BLINK_TIMESTAMPS.append(current_time)
            
            # Extract mouth landmarks for yawning
            mouth_points = [
                (face[MOUTH_TOP[0]].x * w, face[MOUTH_TOP[0]].y * h),
                (face[MOUTH_BOTTOM[0]].x * w, face[MOUTH_BOTTOM[0]].y * h),
                (face[MOUTH_LEFT[0]].x * w, face[MOUTH_LEFT[0]].y * h),
                (face[MOUTH_RIGHT[0]].x * w, face[MOUTH_RIGHT[0]].y * h)
            ]
            mar = mouth_aspect_ratio(mouth_points)
            
            # Calculate head pose
            try:
                pitch, yaw, roll = calculate_head_pose(face, w, h)
            except:
                pitch, yaw, roll = 0, 0, 0
            
            # Run analysis
            analyze_microsleep(ear_avg, frame_delta)
            analyze_blink_rate()
            analyze_yawning(mar, frame_delta)
            analyze_head_nodding(pitch)
            analyze_gaze_distraction(face, w, h)
            determine_system_state()
            
            # Draw dashboard
            frame = draw_dashboard(frame, ear_avg, mar, pitch, yaw, roll)
            
            # Draw alert banner
            frame = draw_alert_banner(frame, CURRENT_ALERT)
        
        # Display
        cv2.imshow("MindState Arena - Fatigue Detection System", frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Reset statistics
            TOTAL_BLINKS = 0
            MICROSLEEP_COUNT = 0
            YAWN_COUNT = 0
            HEAD_NODDING_COUNT = 0
            DISTRACTION_COUNT = 0
            BLINK_TIMESTAMPS.clear()
            print("Statistics reset!")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nSystem shutdown complete.")

if __name__ == "__main__":
    main()
