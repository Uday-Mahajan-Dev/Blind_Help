from ultralytics import YOLO
import cv2
import time
import torch
import threading
from collections import deque
import numpy as np
import pyttsx3  # Standard cross-platform native TTS

# ==============================
# 🔹 CONFIG
# ==============================
USE_PHONE = True
IP_URL = "http://192.0.0.4:8080/video"
INPUT_SIZE = 416
DEPTH_SKIP = 3  # Reduced for faster spatial awareness updates

# ==============================
# 🔹 DEVICE & MODELS
# ==============================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running Core Engine on:", device)

yolo = YOLO("yolov8n.pt")
yolo.to(device)

midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.to(device)
midas.eval()

transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
transform = transforms.small_transform

def init_camera():
    return cv2.VideoCapture(IP_URL) if USE_PHONE else cv2.VideoCapture(0)

cap = init_camera()

# ==============================
# 🔹 INTELLIGENT AUDIO SYSTEM
# ==============================
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 175) # Clear, readable speech pace
audio_lock = threading.Lock()

# Audio State Management Tracking
alert_history = {
    "FORWARD": {"last_spoken": 0, "cooldown": 6.0},
    "LEFT":    {"last_spoken": 0, "cooldown": 3.0},
    "RIGHT":   {"last_spoken": 0, "cooldown": 3.0},
    "STOP":    {"last_spoken": 0, "cooldown": 4.0}
}

def _async_speak(text):
    """Executes audio playback without locking the main computer vision loop."""
    with audio_lock:
        tts_engine.say(text)
        tts_engine.runAndWait()

def smart_speak(action_type, verbal_message):
    """
    Prevents infinite audio looping. Warns once, stops, and only reminds 
    after the designated cooldown period has expired.
    """
    global alert_history
    current_time = time.time()
    state = alert_history[action_type]
    
    if current_time - state["last_spoken"] >= state["cooldown"]:
        state["last_spoken"] = current_time
        threading.Thread(target=_async_speak, args=(verbal_message,), daemon=True).start()

# ==============================
# 🔹 ASSISTIVE NAVIGATION LOGIC
# ==============================
def navigation_logic(detections):
    left, center, right = [], [], []

    for d in detections:
        if d["zone"] == "left":
            left.append(d)
        elif d["zone"] == "center":
            center.append(d)
        else:
            right.append(d)

    # Urgent Close Proximity Hazard Verification
    for obj in center:
        if obj["depth"] < 0.35:  # Critical depth threshold
            return "STOP", f"Stop! Obstacle immediately ahead."

    # General Route Obstruction Verification
    for obj in center:
        if obj["depth"] < 0.65:
            left_clear = all(o["depth"] > 0.65 for o in left)
            right_clear = all(o["depth"] > 0.65 for o in right)

            if right_clear:
                return "RIGHT", "Path blocked. Step right."
            elif left_clear:
                return "LEFT", "Path blocked. Step left."
            else:
                return "STOP", f"Stop. Path completely blocked by {obj['label']}."

    return "FORWARD", "Path clear. Walk forward."

# ==============================
# 🔹 MAIN PROCESSING LOOP
# ==============================
frame_count = 0
depth_map = None
decision_buffer = deque(maxlen=3) # Shorter buffer for faster real-time reaction

while True:
    ret, frame = cap.read()
    if not ret:
        cap.release()
        time.sleep(0.5)
        cap = init_camera()
        continue

    frame = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    frame_count += 1
    h, w = frame.shape[:2]

    # ==============================
    # 🔹 FAST RELATIVE DEPTH
    # ==============================
    if frame_count % DEPTH_SKIP == 0 or depth_map is None:
        input_batch = transform(frame).to(device)
        with torch.no_grad():
            depth = midas(input_batch)
            depth = torch.nn.functional.interpolate(
                depth.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = depth.cpu().numpy()
        # Normalize: Closer objects get lower structural values (closer to 0)
        depth_map = 1.0 - ((depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-5))

    # ==============================
    # 🔹 REAL-TIME YOLO INFERENCE
    # ==============================
    results = yolo(frame, imgsz=INPUT_SIZE, conf=0.30, device=device, verbose=False)
    detections = []
    
    left_zone = w // 3
    right_zone = 2 * w // 3

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = yolo.names[cls]

            # COCO mapping optimizations for standard navigation elements
            # Mapping common furniture items to generic hazard labels
            if label in ["chair", "bench", "couch", "bed"]:
                label = "obstacle"

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Clamp spatial coordinates to frame dimensions
            cx = max(0, min(cx, w - 1))
            cy = max(0, min(cy, h - 1))
            
            d = depth_map[cy][cx] if depth_map is not None else 0.5

            if cx < left_zone:
                zone = "left"
            elif cx < right_zone:
                zone = "center"
            else:
                zone = "right"

            detections.append({"label": label, "zone": zone, "depth": d})
            
            # Draw visual tracking boundaries on testing preview
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ==============================
    # 🔹 EXECUTE ANTI-LOOPING COMMANDS
    # ==============================
    direction, audio_message = navigation_logic(detections)
    
    decision_buffer.append(direction)
    if len(decision_buffer) == 3 and len(set(decision_buffer)) == 1:
        # Action parsed stably -> Process through token bucket filter
        smart_speak(direction, audio_message)

    # Visual Frame Split Renderers
    cv2.line(frame, (left_zone, 0), (left_zone, INPUT_SIZE), (255, 255, 255), 1)
    cv2.line(frame, (right_zone, 0), (right_zone, INPUT_SIZE), (255, 255, 255), 1)
    cv2.imshow("Assisted Vision Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()