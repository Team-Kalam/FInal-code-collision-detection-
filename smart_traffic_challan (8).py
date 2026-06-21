import cv2
import serial
import time
import sqlite3
import random
import string
import os
import smtplib
from email.message import EmailMessage
from datetime import datetime
from ultralytics import YOLO

# ============== CONFIG ==============
SERIAL_PORT = "COM5"        # CHANGE THIS to your ESP32's actual port
BAUD_RATE = 115200

STOP_LINE_Y = 350           # y-coordinate of the stop line. TUNE THIS to match your camera angle.
FINE_AMOUNT = 500           # simulated fine amount (₹) for crossing on red

SNAPSHOT_DIR = "violations"
DB_PATH = "challans.db"

# ---- Collision detection config ----
COLLISION_IOU_THRESHOLD = 0.15   # how much two boxes must overlap to count as a collision (0-1)
COLLISION_SPEED_DROP_THRESHOLD = 40  # px/sec - below this counts as "suddenly stopped" (tune via testing)
COLLISION_DIR = "collisions"
COLLISION_COOLDOWN_FRAMES = 90   # avoid spamming alerts for the same ongoing collision

# ---- Email config ----
SENDER_EMAIL = "itsmeadit69@gmail.com"       # the Gmail account sending the alert
SENDER_APP_PASSWORD = "zvsu pmhv wccz bhby"  # the 16-char App Password
RECEIVER_EMAIL = "editadit057@gmail.com"     # where the collision alert goes

# ---- Demo overspeed config ----
DEMO_PLATE = "XYZ123"                        # the fixed "plate number" assigned to the demo vehicle
FRIEND_EMAIL = "friend_email@gmail.com"      # CHANGE THIS - the friend's email the overspeed challan goes to
SPEED_LIMIT_PX_PER_SEC = 150                 # tune this based on testing - lower = more sensitive
OVERSPEED_FINE = 1000                        # simulated fine amount (₹) for overspeeding
# ======================================


# ---------- Serial Setup ----------
ser = None
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1, write_timeout=1)
    time.sleep(2)  # wait for ESP32 to reset after serial port opens
    print(f"[OK] Serial connected on {SERIAL_PORT}")
except Exception as e:
    print(f"[WARN] Serial not connected ({e}). Continuing without serial output.")

last_state = None  # tracks last sent signal to avoid spamming serial


# ---------- Database Setup ----------
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(COLLISION_DIR, exist_ok=True)
conn = sqlite3.connect(DB_PATH)
conn.execute('''CREATE TABLE IF NOT EXISTS challans
    (id INTEGER PRIMARY KEY, challan_id TEXT, lane TEXT,
     timestamp TEXT, fine_amount INTEGER, image_path TEXT)''')
conn.commit()


def generate_challan_id():
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))


def log_violation(challan_id, lane, frame):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    image_path = os.path.join(SNAPSHOT_DIR, f"{challan_id}_{timestamp}.jpg")
    cv2.imwrite(image_path, frame)

    conn.execute(
        "INSERT INTO challans (challan_id, lane, timestamp, fine_amount, image_path) VALUES (?, ?, ?, ?, ?)",
        (challan_id, lane, timestamp, FINE_AMOUNT, image_path)
    )
    conn.commit()
    print(f"[CHALLAN ISSUED] ID: {challan_id} | Lane: {lane} | Fine: Rs.{FINE_AMOUNT} | {timestamp}")


def compute_iou(box1, box2):
    """Intersection-over-Union between two (x1,y1,x2,y2) boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0:
        return 0.0

    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def send_overspeed_email(plate, speed, frame):
    """Send an overspeed challan email to the friend's address, with snapshot attached."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    image_path = os.path.join(SNAPSHOT_DIR, f"OVERSPEED_{plate}_{timestamp}.jpg")
    cv2.imwrite(image_path, frame)

    try:
        msg = EmailMessage()
        msg["Subject"] = f"🚨 Overspeeding Challan - {plate}"
        msg["From"] = SENDER_EMAIL
        msg["To"] = FRIEND_EMAIL
        msg.set_content(
            f"Dear Vehicle Owner,\n\n"
            f"Your vehicle ({plate}) was detected overspeeding by the traffic monitoring system.\n\n"
            f"Detected Speed: {speed:.1f} px/sec (above the configured limit)\n"
            f"Fine Amount: Rs.{OVERSPEED_FINE}\n"
            f"Time: {timestamp}\n\n"
            f"Snapshot attached as evidence.\n\n"
            f"(This is a demo/test alert from a student traffic monitoring project.)"
        )

        with open(image_path, "rb") as f:
            img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                            filename=os.path.basename(image_path))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            smtp.send_message(msg)

        print(f"[OVERSPEED CHALLAN] {plate} | Speed: {speed:.1f}px/s | Email sent to {FRIEND_EMAIL}")
    except Exception as e:
        print(f"[WARN] Failed to send overspeed email: {e}")


def send_collision_email(image_path, timestamp):
    """Send an email alert with the collision snapshot attached."""
    try:
        msg = EmailMessage()
        msg["Subject"] = f"🚨 Collision Alert - {timestamp}"
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg.set_content(
            f"A possible vehicle collision was detected by the traffic monitoring system.\n\n"
            f"Time: {timestamp}\n"
            f"Snapshot attached.\n\n"
            f"(This is an automated alert from a test/demo system.)"
        )

        with open(image_path, "rb") as f:
            img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="jpeg",
                            filename=os.path.basename(image_path))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
            smtp.send_message(msg)

        print(f"[EMAIL SENT] Collision alert sent to {RECEIVER_EMAIL}")
    except Exception as e:
        print(f"[WARN] Failed to send collision email: {e}")


# ---------- Load model ----------
print("[DEBUG] Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("[DEBUG] Model loaded.")

# ---------- Open webcam ----------
print("[DEBUG] Opening webcam...")
cap = cv2.VideoCapture(0)
print("[DEBUG] Webcam opened:", cap.isOpened())

# track_id (from YOLO tracker) -> random challan ID, assigned once per vehicle
vehicle_ids = {}
# track_ids that have already been fined, so we don't double-fine the same car
fined_ids = set()
# frame counter, used to throttle repeated collision alerts for the same crash
last_collision_frame = -COLLISION_COOLDOWN_FRAMES
frame_count = 0

# ---- Demo overspeed tracking ----
demo_track_id = None                  # the track_id assigned the DEMO_PLATE (first vehicle seen)
prev_centroid = {}                    # track_id -> (cx, cy, timestamp) from the previous frame
overspeed_fined = set()               # track_ids already fined for overspeeding (avoid duplicate emails)

# ---- Collision speed-drop tracking ----
vehicle_speed_history = {}            # track_id -> last known speed (px/sec), used to detect sudden stops

while True:
    ret, frame = cap.read()
    if not ret:
        print("[DEBUG] Frame read failed, breaking loop.")
        break

    frame_count += 1
    if frame_count == 1:
        print("[DEBUG] First frame captured successfully.")

    frame_center = frame.shape[1] // 2
    left_count = 0
    right_count = 0
    current_boxes = []  # collect this frame's boxes for collision checking

    if frame_count == 1:
        print("[DEBUG] Running first YOLO track() call...")

    # Detect + track vehicles (persist=True keeps IDs consistent across frames)
    results = model.track(
        frame,
        classes=[2, 3, 5, 7],  # car, motorcycle, bus, truck
        conf=0.4,
        imgsz=320,
        verbose=False,
        persist=True
    )

    if frame_count == 1:
        print("[DEBUG] First track() call done.")

    boxes = results[0].boxes

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # YOLO tracker ID (None if tracker hasn't assigned one yet)
        track_id = int(box.id[0]) if box.id is not None else None

        # Assign a persistent random challan ID to this vehicle
        if track_id is not None and track_id not in vehicle_ids:
            vehicle_ids[track_id] = generate_challan_id()

        # ---- Demo plate assignment: first vehicle ever seen becomes DEMO_PLATE ----
        if demo_track_id is None and track_id is not None:
            demo_track_id = track_id
            print(f"[DEMO PLATE ASSIGNED] track_id {track_id} -> {DEMO_PLATE}")

        # ---- Speed calculation (pixels/second) for ALL vehicles ----
        # Used both for demo overspeed detection and for collision speed-drop detection
        current_speed = 0.0
        if track_id is not None:
            now = time.time()
            if track_id in prev_centroid:
                pcx, pcy, ptime = prev_centroid[track_id]
                dt = now - ptime
                if dt > 0:
                    pixel_dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                    current_speed = pixel_dist / dt  # px/sec

                    if (track_id == demo_track_id and
                            current_speed > SPEED_LIMIT_PX_PER_SEC and
                            track_id not in overspeed_fined):
                        overspeed_fined.add(track_id)
                        send_overspeed_email(DEMO_PLATE, current_speed, frame)

            prev_centroid[track_id] = (cx, cy, now)
            vehicle_speed_history[track_id] = current_speed

        challan_id = vehicle_ids.get(track_id, "N/A")
        display_label = DEMO_PLATE if track_id == demo_track_id else challan_id
        lane = "LEFT" if cx < frame_center else "RIGHT"

        if lane == "LEFT":
            left_count += 1
            color = (0, 255, 0)
        else:
            right_count += 1
            color = (255, 0, 0)

        # ---------- Violation check ----------
        # A lane is "red" if it's NOT the lane currently signaled green
        lane_is_red = (
            (lane == "LEFT" and last_state == "R") or
            (lane == "RIGHT" and last_state == "L")
        )

        if (lane_is_red and cy > STOP_LINE_Y and
                track_id is not None and track_id not in fined_ids):
            fined_ids.add(track_id)
            log_violation(challan_id, lane, frame)
            color = (0, 0, 255)  # red box for violator

        # Draw box + ID label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(frame, display_label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        current_boxes.append((track_id, x1, y1, x2, y2))

    if frame_count == 1:
        print(f"[DEBUG] Box loop done. {len(current_boxes)} boxes found.")

    # ---------- Collision check ----------
    # A collision needs BOTH: high box overlap AND at least one vehicle suddenly slowing down.
    # This avoids flagging cars that simply pass close to each other without crashing.
    collision_detected = False
    for i in range(len(current_boxes)):
        for j in range(i + 1, len(current_boxes)):
            id_i, x1_i, y1_i, x2_i, y2_i = current_boxes[i]
            id_j, x1_j, y1_j, x2_j, y2_j = current_boxes[j]
            box_i = (x1_i, y1_i, x2_i, y2_i)
            box_j = (x1_j, y1_j, x2_j, y2_j)

            iou = compute_iou(box_i, box_j)
            if iou <= COLLISION_IOU_THRESHOLD:
                continue

            # Check if either vehicle's speed dropped sharply vs its own history
            speed_i = vehicle_speed_history.get(id_i, 0.0)
            speed_j = vehicle_speed_history.get(id_j, 0.0)
            sudden_stop = (speed_i < COLLISION_SPEED_DROP_THRESHOLD or
                           speed_j < COLLISION_SPEED_DROP_THRESHOLD)

            if sudden_stop:
                collision_detected = True
                cv2.rectangle(frame, (x1_i, y1_i), (x2_i, y2_i), (0, 0, 255), 4)
                cv2.rectangle(frame, (x1_j, y1_j), (x2_j, y2_j), (0, 0, 255), 4)
                cv2.putText(frame, "COLLISION!", (x1_i, y1_i - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    if collision_detected and (frame_count - last_collision_frame) > COLLISION_COOLDOWN_FRAMES:
        last_collision_frame = frame_count
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        image_path = os.path.join(COLLISION_DIR, f"collision_{timestamp}.jpg")
        cv2.imwrite(image_path, frame)
        print(f"[COLLISION DETECTED] Snapshot saved: {image_path}")
        send_collision_email(image_path, timestamp)

    # Lane divider
    cv2.line(frame, (frame_center, 0), (frame_center, frame.shape[0]), (0, 255, 255), 2)
    # Stop line
    cv2.line(frame, (0, STOP_LINE_Y), (frame.shape[1], STOP_LINE_Y), (0, 165, 255), 2)

    # ---------- Traffic Decision ----------
    if left_count > right_count:
        signal = "LEFT GREEN"
        current_state = "L"
    elif right_count > left_count:
        signal = "RIGHT GREEN"
        current_state = "R"
    else:
        signal = "EQUAL TRAFFIC"
        current_state = "E"

    if current_state != last_state:
        if ser is not None:
            if frame_count == 1:
                print("[DEBUG] About to write to serial...")
            try:
                ser.write(current_state.encode())
                if frame_count == 1:
                    print("[DEBUG] Serial write done.")
            except Exception as e:
                print(f"[WARN] Serial write failed: {e}")
        last_state = current_state
        print(f"Sent to ESP32: {current_state}")

    # ---------- HUD ----------
    cv2.putText(frame, f"Left Lane: {left_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Right Lane: {right_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(frame, signal, (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(frame, f"Challans issued: {len(fined_ids)}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    if frame_count == 1:
        print("[DEBUG] About to call imshow for the first time...")

    cv2.imshow("Smart Traffic System", frame)

    if frame_count == 1:
        print("[DEBUG] imshow() called. Window should be visible now.")

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
if ser is not None:
    ser.close()
conn.close()
