import os
import csv
import json
import time
import threading
from collections import deque, defaultdict
from datetime import datetime

import cv2
import torch
import cvzone
import yaml
from ultralytics import YOLO

classNames = ["With Helmet", "Without Helmet"]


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


class AlreadyRunningError(Exception):
    pass


class HelmetMonitor:
    """
    Wraps the YOLO person-tracking + helmet-classification pipeline.
    One instance is created at API startup and reused across runs; models are
    loaded once. Each call to start() spins up a fresh run (own output folder,
    own track state) in a background thread.
    """

    def __init__(self, config_path="config.yaml"):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.helmet_weights = self.cfg["paths"]["helmet_weights"]
        self.person_weights = self.cfg["paths"]["person_weights"]
        self.base_output_dir = self.cfg["paths"]["output_dir"]

        self.conf_thresh = self.cfg["detection"]["conf_threshold"]
        self.head_region_frac = self.cfg["detection"]["head_region_frac"]

        self.label_smooth_n = self.cfg["tracking"]["label_smooth_frames"]
        self.stale_after_n = self.cfg["tracking"]["stale_after_frames"]

        self.event_min_frames = self.cfg["events"]["min_frames"]
        self.event_cooldown_s = self.cfg["events"]["cooldown_seconds"]

        self.target_sample_shots = self.cfg["output"]["target_sample_screenshots"]

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.device_str = (
            f"GPU ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "CPU"
        )

        # Models loaded once, reused across runs.
        self.helmet_model = YOLO(self.helmet_weights)
        self.person_model = YOLO(self.person_weights)

        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._thread = None

        self._known_runs = {}  # run_id -> run_dir, for safe screenshot lookups

        self._reset_state()

    # State management
    def _reset_state(self):
        self.is_running = False
        self.source_type = None      # "upload" | "webcam"
        self.source_label = None     # filename or "Webcam 0"
        self.run_id = None
        self.run_dir = None
        self.error = None

        self.frame_idx = 0
        self.total_frames_in = 0
        self.fps_in = 0.0
        self.width = 0
        self.height = 0

        self.events = []
        self.latest_jpeg = None

        self.start_time = None
        self.end_time = None
        self.fps_processed = 0.0

        self.csv_path = None
        self.json_path = None
        self.video_output_path = None
        self.sample_shots = []

        self.track_label_hist = defaultdict(lambda: deque(maxlen=self.label_smooth_n))
        self.track_last_seen = defaultdict(lambda: -999)
        self.track_event_active = defaultdict(bool)
        self.track_last_event_time = defaultdict(lambda: -999.0)
        self.track_no_helmet_streak = defaultdict(int)

    def start(self, source, source_type, source_label=None):
        """
        source: file path (str) for "upload", or camera index (int) for "webcam"
        """
        with self._lock:
            if self.is_running:
                raise AlreadyRunningError("A run is already in progress. Stop it first.")
            self._reset_state()
            self.is_running = True
            self.source_type = source_type
            self.source_label = source_label or str(source)
            self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = os.path.join(self.base_output_dir, f"run_{self.run_id}")
            self._known_runs[self.run_id] = self.run_dir
            self._stop_flag.clear()

        self._thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self._thread.start()
        return self.run_id

    def stop(self):
        with self._lock:
            if not self.is_running:
                return False
        self._stop_flag.set()
        return True

    # Worker
    def _run(self, source):
        violation_dir = os.path.join(self.run_dir, "violation_screenshots")
        sample_dir = os.path.join(self.run_dir, "sample_screenshots")
        os.makedirs(violation_dir, exist_ok=True)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            with self._lock:
                self.error = f"Could not open source: {source}"
                self.is_running = False
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        total_frames_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 0/garbage for webcam

        with self._lock:
            self.fps_in = fps
            self.width = width
            self.height = height
            self.total_frames_in = max(total_frames_in, 0)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_output_path = os.path.join(self.run_dir, "output_video.mp4")
        out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

        events = []
        frame_idx = 0
        t_start = time.time()

        try:
            while not self._stop_flag.is_set():
                success, img = cap.read()
                if not success:
                    break

                frame_idx += 1
                t_sec = frame_idx / fps

                person_results = self.person_model.track(
                    img, persist=True, classes=[0], conf=self.conf_thresh,
                    device=self.device, verbose=False,
                )[0]

                helmet_results = self.helmet_model.predict(
                    img, conf=self.conf_thresh, device=self.device, verbose=False
                )

                helmet_dets = []
                for r in helmet_results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        label = classNames[cls] if cls < len(classNames) else f"Class {cls}"
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        helmet_dets.append({
                            "box": (x1, y1, x2, y2), "center": (cx, cy),
                            "class": label, "conf": conf,
                        })

                if person_results.boxes is not None and person_results.boxes.id is not None:
                    ids = person_results.boxes.id.int().tolist()
                    pboxes = person_results.boxes.xyxy.tolist()

                    for track_id, pbox in zip(ids, pboxes):
                        hx1, hy1, hx2, hy2 = head_region(pbox, self.head_region_frac)

                        best_match, best_conf = None, -1.0
                        for det in helmet_dets:
                            cx, cy = det["center"]
                            if point_in_box(cx, cy, (hx1, hy1, hx2, hy2)) and det["conf"] > best_conf:
                                best_match, best_conf = det, det["conf"]

                        current_conf = 0.0
                        if best_match:
                            self.track_label_hist[track_id].append(best_match["class"])
                            self.track_last_seen[track_id] = frame_idx
                            current_conf = best_match["conf"]

                        frames_since_seen = frame_idx - self.track_last_seen[track_id]
                        confirmed_label = (
                            "Unknown" if frames_since_seen > self.stale_after_n
                            else majority_label(self.track_label_hist[track_id])
                        )

                        if confirmed_label == "Without Helmet":
                            self.track_no_helmet_streak[track_id] += 1
                        else:
                            self.track_no_helmet_streak[track_id] = 0
                            self.track_event_active[track_id] = False

                        fire_event = (
                            confirmed_label == "Without Helmet"
                            and self.track_no_helmet_streak[track_id] >= self.event_min_frames
                            and not self.track_event_active[track_id]
                            and (t_sec - self.track_last_event_time[track_id]) >= self.event_cooldown_s
                        )

                        if fire_event:
                            self.track_event_active[track_id] = True
                            self.track_last_event_time[track_id] = t_sec
                            shot_name = f"violation_{len(events)+1:03d}_track{track_id}_f{frame_idx}.jpg"
                            shot_path = os.path.join(violation_dir, shot_name)
                            cv2.imwrite(shot_path, img)
                            events.append({
                                "timestamp_sec": round(t_sec, 2),
                                "frame": frame_idx,
                                "class": "Without Helmet",
                                "confidence": round(current_conf, 3),
                                "track_id": int(track_id),
                                "screenshot_path": shot_path,
                                "screenshot_name": shot_name,
                            })

                        color = (0, 255, 0) if confirmed_label == "With Helmet" else \
                                (0, 0, 255) if confirmed_label == "Without Helmet" else (0, 165, 255)
                        x1, y1, x2, y2 = map(int, pbox)
                        w, h = x2 - x1, y2 - y1

                        cvzone.cornerRect(img, (x1, y1, w, h), colorC=color, colorR=color)
                        cvzone.putTextRect(
                            img, f"ID {track_id} {confirmed_label} {current_conf:.2f}",
                            (max(0, x1), max(35, y1)),
                            scale=1, thickness=2, colorR=color, colorT=(255, 255, 255),
                        )

                out.write(img)

                ok, buf = cv2.imencode(".jpg", img)
                jpeg_bytes = buf.tobytes() if ok else None

                with self._lock:
                    self.frame_idx = frame_idx
                    self.events = events
                    if jpeg_bytes:
                        self.latest_jpeg = jpeg_bytes
                    elapsed = time.time() - t_start
                    self.fps_processed = frame_idx / elapsed if elapsed > 0 else 0.0

        finally:
            cap.release()
            out.release()

            t_end = time.time()

            csv_path = os.path.join(self.run_dir, "events.csv")
            json_path = os.path.join(self.run_dir, "events.json")
            with open(csv_path, "w", newline="") as f:
                writer_csv = csv.DictWriter(f, fieldnames=[
                    "timestamp_sec", "frame", "class", "confidence",
                    "track_id", "screenshot_path", "screenshot_name",
                ])
                writer_csv.writeheader()
                for e in events:
                    writer_csv.writerow(e)
            with open(json_path, "w") as f:
                json.dump(events, f, indent=2)

            sample_shots = []
            if len(events) == 0 and self.source_type == "upload" and self.total_frames_in > 0:
                os.makedirs(sample_dir, exist_ok=True)
                cap2 = cv2.VideoCapture(source)
                step = max(1, self.total_frames_in // (self.target_sample_shots + 1))
                for i in range(1, self.target_sample_shots + 1):
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, min(i * step, self.total_frames_in - 1))
                    ok, fr = cap2.read()
                    if ok:
                        p = os.path.join(sample_dir, f"sample_{i:03d}.jpg")
                        cv2.imwrite(p, fr)
                        sample_shots.append(p)
                cap2.release()

            with self._lock:
                self.csv_path = csv_path
                self.json_path = json_path
                self.video_output_path = video_output_path
                self.sample_shots = sample_shots
                self.end_time = t_end
                self.is_running = False
                self._stop_flag.clear()

    # Read-only accessors for the API layer
    def get_status(self):
        with self._lock:
            elapsed = None
            if self.start_time is None and self.frame_idx:
                pass
            return {
                "is_running": self.is_running,
                "error": self.error,
                "run_id": self.run_id,
                "source_type": self.source_type,
                "source_label": self.source_label,
                "device": self.device_str,
                "frame_idx": self.frame_idx,
                "total_frames_in": self.total_frames_in,
                "fps_in": round(self.fps_in, 2) if self.fps_in else None,
                "fps_processed": round(self.fps_processed, 2),
                "event_count": len(self.events),
                "csv_path": self.csv_path,
                "json_path": self.json_path,
                "video_output_path": self.video_output_path,
                "width": self.width,
                "height": self.height,
            }

    def get_events(self):
        with self._lock:
            return list(self.events)

    def get_latest_jpeg(self):
        with self._lock:
            return self.latest_jpeg

    def resolve_screenshot(self, run_id, filename):
        """Safe path resolution: only serves files under a known run's screenshot dirs."""
        run_dir = self._known_runs.get(run_id)
        if not run_dir:
            return None
        filename = os.path.basename(filename)  # block path traversal
        for sub in ("violation_screenshots", "sample_screenshots"):
            candidate = os.path.join(run_dir, sub, filename)
            if os.path.isfile(candidate):
                return candidate
        return None
