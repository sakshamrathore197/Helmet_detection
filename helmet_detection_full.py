
import cv2
import os
import csv
import json
import time
import yaml
import torch
import cvzone
from collections import deque, defaultdict
from ultralytics import YOLO

# Load Config
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

HELMET_WEIGHTS      = cfg["paths"]["helmet_weights"]
PERSON_WEIGHTS       = cfg["paths"]["person_weights"]
VIDEO_PATH            = cfg["paths"]["input_video"]
OUTPUT_DIR            = cfg["paths"]["output_dir"]

CONF_THRESH           = cfg["detection"]["conf_threshold"]
HEAD_REGION_FRAC      = cfg["detection"]["head_region_frac"]

LABEL_SMOOTH_N        = cfg["tracking"]["label_smooth_frames"]
STALE_AFTER_N          = cfg["tracking"]["stale_after_frames"]

EVENT_MIN_FRAMES      = cfg["events"]["min_frames"]
EVENT_COOLDOWN_S      = cfg["events"]["cooldown_seconds"]

TARGET_SAMPLE_SHOTS   = cfg["output"]["target_sample_screenshots"]
SHOW_DISPLAY          = cfg["output"]["show_display"]

classNames = ["With Helmet", "Without Helmet"]

OUTPUT_VIDEO      = os.path.join(OUTPUT_DIR, "output_video.mp4")
VIOLATION_DIR     = os.path.join(OUTPUT_DIR, "violation_screenshots")  # real no-helmet events
SAMPLE_DIR        = os.path.join(OUTPUT_DIR, "sample_screenshots")     # neutral frames, only if 0 events

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VIOLATION_DIR, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEVICE_STR = f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"


# Load Models
helmet_model = YOLO(HELMET_WEIGHTS)
person_model = YOLO(PERSON_WEIGHTS)

# -------------------------------
# Open Video
# -------------------------------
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

# -------------------------------
# Per-track state
# -------------------------------
track_label_hist      = defaultdict(lambda: deque(maxlen=LABEL_SMOOTH_N))
track_last_seen        = defaultdict(lambda: -999)
track_event_active     = defaultdict(bool)
track_last_event_time  = defaultdict(lambda: -999.0)
track_no_helmet_streak = defaultdict(int)

events = []  # each event -> one CSV/JSON row, one violation screenshot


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


# -------------------------------
# Process Video
# -------------------------------
frame_idx = 0
t_start = time.time()
seen_track_ids = set()

while True:
    success, img = cap.read()
    if not success:
        print("Video processing completed.")
        break

    frame_idx += 1
    t_sec = frame_idx / fps

    # Step 1: Person Tracking (stable ID + box even through brief detection gaps)
    person_results = person_model.track(
        img, persist=True, classes=[0], conf=CONF_THRESH, device=DEVICE, verbose=False
    )[0]

    # Step 2: Helmet Detection (your trained model, unchanged)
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

    # Step 3: Head-Region Matching + Label Smoothing + Event Generation
    if person_results.boxes is not None and person_results.boxes.id is not None:
        ids = person_results.boxes.id.int().tolist()
        pboxes = person_results.boxes.xyxy.tolist()

        for track_id, pbox in zip(ids, pboxes):
            seen_track_ids.add(track_id)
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
                shot_name = f"violation_{len(events)+1:03d}_track{track_id}_f{frame_idx}.jpg"
                shot_path = os.path.join(VIOLATION_DIR, shot_name)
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

# -------------------------------
# Write events.csv / events.json (one row per event — count MUST match)
# -------------------------------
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

# Sanity check: event count MUST equal CSV/JSON row count (fixes report inconsistency)
with open(csv_path) as f:
    csv_row_count = sum(1 for _ in f) - 1  # minus header
assert csv_row_count == len(events), "Event count does not match CSV rows — bug, do not ship."
assert len(events) == len(json.load(open(json_path))), "Event count does not match JSON rows — bug."

# -------------------------------
# Screenshots — ONLY generate/label "sample" frames if there were ZERO real events.
# Never present neutral samples as if they were violation evidence.
# -------------------------------
sample_shots = []
if len(events) == 0:
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    cap2 = cv2.VideoCapture(VIDEO_PATH)
    step = max(1, total_frames_in // (TARGET_SAMPLE_SHOTS + 1))
    for i in range(1, TARGET_SAMPLE_SHOTS + 1):
        cap2.set(cv2.CAP_PROP_POS_FRAMES, min(i * step, total_frames_in - 1))
        ok, fr = cap2.read()
        if ok:
            p = os.path.join(SAMPLE_DIR, f"sample_{i:03d}.jpg")
            cv2.imwrite(p, fr)
            sample_shots.append(p)
    cap2.release()



print("Output video saved to:", OUTPUT_VIDEO)
print(f"Frames: {frame_idx} | Time: {total_time_s:.1f}s | FPS: {fps_processed:.2f}")
print(f"Events: {len(events)} (CSV rows verified: {csv_row_count})")
print("Proof package folder:", OUTPUT_DIR)
