import cv2
import os
import csv
import json
import time
import torch
import cvzone
from collections import deque, defaultdict
from ultralytics import YOLO

# CONFIG
HELMET_WEIGHTS   = "Weights/best22.pt"      
PERSON_WEIGHTS   = "yolov8n.pt"              
VIDEO_PATH       = "Media/20sec.mp4"
OUTPUT_DIR       = "proof_package"
OUTPUT_VIDEO     = os.path.join(OUTPUT_DIR, "output_video3.mp4")
SCREENSHOT_DIR   = os.path.join(OUTPUT_DIR, "screenshots")

CONF_THRESH      = 0.30
HEAD_REGION_FRAC = 0.40    # top 40% of a person's box = head region, used to match helmet detections
LABEL_SMOOTH_N   = 7       # rolling window (frames) for majority-vote label smoothing
STALE_AFTER_N    = 15      # frames with no head detection before a track's label -> "Unknown"
EVENT_MIN_FRAMES = 5       # consecutive confirmed "Without Helmet" frames before an event fires
EVENT_COOLDOWN_S = 3.0     # min seconds between repeat events for the same track
TARGET_SCREENSHOTS = 10
SHOW_DISPLAY     = True    # set False for accurate FPS benchmarking (imshow/waitKey adds delay)

classNames = ["With Helmet", "Without Helmet"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_STR = f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"

# Load Models
helmet_model = YOLO(HELMET_WEIGHTS)
person_model = YOLO(PERSON_WEIGHTS)


# Open Video
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Resolution : {width}x{height}")
print(f"FPS        : {fps}")
print(f"Device     : {DEVICE_STR}")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Per-track state (for stability + events)
track_label_hist       = defaultdict(lambda: deque(maxlen=LABEL_SMOOTH_N))
track_last_seen         = defaultdict(lambda: -999)
track_event_active      = defaultdict(bool)
track_last_event_time   = defaultdict(lambda: -999.0)
track_no_helmet_streak  = defaultdict(int)

events = []  

def head_region(box, frac):
    x1, y1, x2, y2 = box
    return (x1, y1, x2, y1 + (y2 - y1) * frac)


def point_in_box(px, py, box):
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


def majority_label(hist):
    if not hist:
        return "Unknown"
    counts = defaultdict(int)
    for lbl in hist:
        counts[lbl] += 1
    return max(counts, key=counts.get)



# Process Video
frame_idx = 0
t_start = time.time()

while True:
    success, img = cap.read()
    if not success:
        print("Video processing completed.")
        break

    frame_idx += 1
    t_sec = frame_idx / fps

    # Track persons -> stable ID + box even through brief detection gaps
    person_results = person_model.track(
        img, persist=True, classes=[0], conf=CONF_THRESH, device=DEVICE, verbose=False
    )[0]

    # Your existing helmet/no-helmet detection (unchanged model, unchanged classNames)
    helmet_results = helmet_model.predict(img, conf=CONF_THRESH, device=DEVICE, verbose=False)

    helmet_dets = []
    for r in helmet_results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = classNames[cls] if cls < len(classNames) else f"Class {cls}"
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            helmet_dets.append({"box": (x1, y1, x2, y2), "center": (cx, cy),
                                 "class": label, "conf": conf})

    # 3. Match each tracked person to the best helmet/no-helmet detection in their head region
    if person_results.boxes is not None and person_results.boxes.id is not None:
        ids = person_results.boxes.id.int().tolist()
        pboxes = person_results.boxes.xyxy.tolist()

        for track_id, pbox in zip(ids, pboxes):
            hx1, hy1, hx2, hy2 = head_region(pbox, HEAD_REGION_FRAC)

            best_match, best_conf = None, -1.0
            for det in helmet_dets:
                cx, cy = det["center"]
                if point_in_box(cx, cy, (hx1, hy1, hx2, hy2)) and det["conf"] > best_conf:
                    best_match, best_conf = det, det["conf"]

            current_conf = 0.0
            if best_match:
                track_label_hist[track_id].append(best_match["class"])
                track_last_seen[track_id] = frame_idx
                current_conf = best_match["conf"]

            frames_since_seen = frame_idx - track_last_seen[track_id]
            confirmed_label = (
                "Unknown" if frames_since_seen > STALE_AFTER_N
                else majority_label(track_label_hist[track_id])
            )

            # --- event logic (debounced + cooldown) ---
            if confirmed_label == "Without Helmet":
                track_no_helmet_streak[track_id] += 1
            else:
                track_no_helmet_streak[track_id] = 0
                track_event_active[track_id] = False

            fire_event = (
                confirmed_label == "Without Helmet"
                and track_no_helmet_streak[track_id] >= EVENT_MIN_FRAMES
                and not track_event_active[track_id]
                and (t_sec - track_last_event_time[track_id]) >= EVENT_COOLDOWN_S
            )

            if fire_event:
                track_event_active[track_id] = True
                track_last_event_time[track_id] = t_sec
                shot_name = f"event_{len(events)+1:03d}_track{track_id}_f{frame_idx}.jpg"
                shot_path = os.path.join(SCREENSHOT_DIR, shot_name)
                cv2.imwrite(shot_path, img)
                events.append({
                    "timestamp_sec": round(t_sec, 2),
                    "frame": frame_idx,
                    "class": "Without Helmet",
                    "confidence": round(current_conf, 3),
                    "track_id": int(track_id),
                    "screenshot_path": shot_path,
                })

            color = (0, 255, 0) if confirmed_label == "With Helmet" else \
                    (0, 0, 255) if confirmed_label == "Without Helmet" else (0, 165, 255)
            x1, y1, x2, y2 = map(int, pbox)
            w, h = x2 - x1, y2 - y1

            cvzone.cornerRect(img, (x1, y1, w, h), colorC=color, colorR=color)
            cvzone.putTextRect(
                img, f"ID {track_id} {confirmed_label} {current_conf:.2f}",
                (max(0, x1), max(35, y1)),
                scale=1, thickness=2, colorR=color, colorT=(255, 255, 255)
            )

    out.write(img)

    if SHOW_DISPLAY:
        display = cv2.resize(img, (1280, 720))
        cv2.imshow("Helmet Detection", display)
        key = cv2.waitKey(30)
        if key == ord('q'):
            break

cap.release()
out.release()
cv2.destroyAllWindows()

t_end = time.time()
total_time_s = t_end - t_start
fps_processed = frame_idx / total_time_s if total_time_s > 0 else 0


csv_path = os.path.join(OUTPUT_DIR, "events.csv")
json_path = os.path.join(OUTPUT_DIR, "events.json")
with open(csv_path, "w", newline="") as f:
    writer_csv = csv.DictWriter(f, fieldnames=[
        "timestamp_sec", "frame", "class", "confidence", "track_id", "screenshot_path"])
    writer_csv.writeheader()
    for e in events:
        writer_csv.writerow(e)
with open(json_path, "w") as f:
    json.dump(events, f, indent=2)


# TARGET_SCREENSHOTS if fewer real events occurred
final_shots = [e["screenshot_path"] for e in events]
if len(final_shots) < TARGET_SCREENSHOTS:
    cap2 = cv2.VideoCapture(VIDEO_PATH)
    needed = TARGET_SCREENSHOTS - len(final_shots)
    step = max(1, total_frames_in // (needed + 1))
    for i in range(1, needed + 1):
        cap2.set(cv2.CAP_PROP_POS_FRAMES, min(i * step, total_frames_in - 1))
        ok, fr = cap2.read()
        if ok:
            p = os.path.join(SCREENSHOT_DIR, f"sample_{i:03d}.jpg")
            cv2.imwrite(p, fr)
            final_shots.append(p)
    cap2.release()
final_shots = final_shots[:TARGET_SCREENSHOTS]


print("Output video saved to:", OUTPUT_VIDEO)
print(f"Frames: {frame_idx} | Time: {total_time_s:.1f}s | FPS: {fps_processed:.2f}")
print(f"Events: {len(events)} | Screenshots: {len(final_shots)}")
print("Proof package folder:", OUTPUT_DIR)