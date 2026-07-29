# 🪖 Helmet Detection & Person Tracking System

An AI-powered computer vision system that detects whether workers are wearing safety helmets and tracks individuals across video frames. The system combines a custom YOLOv8 helmet detection model with YOLOv8 + ByteTrack person tracking to provide stable tracking, event logging, and screenshot evidence.

---

# Features

- Detects **With Helmet** and **Without Helmet**
- Multi-person tracking using **ByteTrack**
- Persistent Track IDs across frames
- Label smoothing to reduce flickering
- Automatic screenshot capture for safety violations
- CSV & JSON event logging
- Video processing with annotated output
- GPU acceleration supported
- Unknown state handling when helmet visibility is lost
- RTSP Support

---

# Technology Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python 3 |
| Computer Vision | OpenCV |
| AI Model | YOLOv8 |
| Person Detection | YOLOv8n (COCO) |
| Helmet Detection | Custom Trained YOLOv8 Model |
| Tracking | ByteTrack |
| Output Formats | MP4, CSV, JSON, PNG |

---

# Project Structure

```
Helmet_Detection/
│
├── app/
│   ├── static/
│   │   ├── uploads/
│   │   ├── config.yaml
│   │   ├── dashboard.html
│   │   └── main.py
│
├── Media/
├── output/
├── proof_package/
│   ├── sample_screenshots/
│   ├── screenshots/
│   ├── violation_screenshots/
│   ├── events.csv
│   ├── events.json
│   ├── output_video.mp4
│   └── output_video2.mp4
│
├── Weights/
│   └── best.pt
│
├── offline_processor.py
├── processor_core.py
├── README.md
├── report.md
├── requirements.txt
└── yolov8n.pt

```
---

# Model Configuration

| Parameter | Value |
|------------|-------|
| Helmet Model | `Weights/best22.pt` |
| Person Model | `yolov8n.pt` |
| Helmet Classes | With Helmet, Without Helmet |
| Confidence Threshold | 0.30 |
| Head Region Fraction | 0.40 |
| Label Smoothing | 7 Frames |
| Unknown Timeout | 15 Frames |
| Event Trigger | 5 Consecutive "Without Helmet" Frames |
| Event Cooldown | 3 Seconds |

---

## Training details
- Dataset source: RoboFlow (https://universe.roboflow.com/joseph-nelson/hard-hat-workers)
- Total images: 1413
- With Helmet / Without Helmet image counts: 1297/256

## Why some persons are not detected continuously
- The helmet model detects head/helmet regions frame-by-frame and can miss a
  frame due to motion blur, head turned away from camera, partial occlusion,
  or small head size at distance.
- Person-level tracking bridges these gaps: the track persists through a
  brief miss, and the label is smoothed over 7 frames instead
  of flickering.
- After 15 frames with no head detection, a track's label is
  explicitly "Unknown" rather than guessed, and no event fires during that time.

# Detection Workflow

1. Read each frame from the input video.
2. Detect all persons using YOLOv8n.
3. Assign a unique Track ID using ByteTrack.
4. Detect helmets using the custom YOLOv8 model.
5. Match helmet detections to the upper head region of tracked persons.
6. Apply label smoothing across multiple frames.
7. Generate a safety event if a person is confirmed without a helmet.
8. Save screenshots and log event details.
9. Write the processed frame to the output video.

---

# Output Files

After processing, the following files are generated:

```
output.mp4
events.csv
events.json
screenshots/
```

### CSV Report

Contains:

- Timestamp
- Frame Number
- Track ID
- Detection Class
- Confidence Score
- Screenshot Path

### JSON Report

Stores the same event information in JSON format for API or dashboard integration.

---

# Performance

| Metric | Value |
|---------|-------|
| Device | NVIDIA GeForce RTX 4070 Laptop GPU |
| Frames Processed | 491 |
| Processing Time | 113.9 seconds |
| Effective FPS | 4.31 |
| Source Video FPS | 41.06 |

---

# Event Logic

An event is generated only when:

- The same tracked person is classified as **Without Helmet**
- The detection remains stable for **5 consecutive frames**
- The event is outside the **3-second cooldown period**

This reduces false alarms caused by temporary detection errors.

---

# Handling Missing Detections

The system improves stability by:

- Maintaining Track IDs with ByteTrack
- Using a 7-frame majority vote to smooth labels
- Marking tracks as **Unknown** after 15 frames without a valid helmet detection
- Preventing false violation events during the Unknown state

---

# Known Limitations

- Two-stage detection pipeline increases processing time.
- Small or distant heads may not be detected reliably.
- Motion blur and occlusions can reduce accuracy.
- Head-region matching may occasionally associate detections incorrectly in crowded scenes.
- ByteTrack does not perform long-term person re-identification.
- Model accuracy depends on the quality and diversity of the training dataset.

---

# Planned Improvements

- Fine-tune the helmet model using site-specific footage.
- Improve inference speed using TensorRT or ONNX optimization.
- Add Kalman filtering for smoother bounding boxes.
- Integrate person re-identification to reduce Track ID switches.
- Support real-time webcam and RTSP camera streams.
- Build a web dashboard for live monitoring and analytics.
- Add email and SMS alerts for safety violations.
- Export reports in PDF and Excel formats.

---

# Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Helmet-Detection.git
cd Helmet-Detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Run the Project

```bash
python helmet_detection_full.py
```
---

# Requirements

- Python 3.10+
- OpenCV
- Ultralytics YOLOv8
- NumPy
- ByteTrack
- FastAPI (optional)
- CUDA-enabled GPU (recommended)

---

# Future Scope

- Real-time CCTV monitoring
- Construction site safety analytics
- Factory PPE compliance
- Industrial safety automation
- Smart city surveillance
- AI-based workplace safety monitoring

---

# Author

**Saksham Rathore**

Computer Science Student | Machine Learning & Computer Vision Enthusiast

---

# License

This project is intended for educational and research purposes. You may modify and extend it according to your requirements.