# Helmet Detection Proof Package Report

## Model & Config (from config.yaml)
- Helmet classifier model: `Weights/best22.pt`
- Person tracker model: `yolov8n.pt` (COCO-pretrained, class: person)
- Classes supported by helmet model: ['With Helmet', 'Without Helmet']
- Confidence threshold: 0.3
- Head-region fraction used for matching: 0.4
- Label smoothing window: 7 frames (majority vote)
- Track marked "Unknown" after 15 frames with no head detection
- Event fires after 5 consecutive confirmed "Without Helmet" frames,
  3.0s cooldown per track

## Performance
- Device used: CPU
- Frames processed: 444 / 444
- Unique person tracks seen: 3
- Total processing time: 40.4 sec (includes on-screen display if enabled)
- Effective processing FPS: 10.98
- Source video FPS: 25.00

## Events
- Total "Without Helmet" violation events logged: 5
- Violation screenshots (5): see `violation_screenshots/` — one per event, filename pattern
  `violation_<N>_track<ID>_f<frame>.jpg`
- Event log: `events.csv` / `events.json` (5 rows — verified to match event count)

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

## Known limitations
1. Two-stage pipeline (separate person + helmet models) adds per-frame latency.
2. Small/distant heads, heavy occlusion, extreme angles, or non-standard
   headwear can cause missed/incorrect detections.
3. Head-region matching uses a simple top-fraction-of-box heuristic; can
   mis-associate detections in crowded/overlapping scenes.
4. Track ID switches can occur after long full occlusions (no long-term re-ID).
5. Model accuracy bounded by training dataset's coverage of hard hat
   colors/styles and camera conditions.

## Planned improvements
- Fine-tune the helmet model on this site's actual footage.
- Add box smoothing (Kalman filter) for steadier bounding boxes.
- Add re-identification to reduce ID switches after long occlusions.
- Benchmark with `show_display: false` in config.yaml for accurate throughput.
