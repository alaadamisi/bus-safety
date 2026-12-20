# Window Monitoring — Implementation & Test Report
**Team member:** Samer  
**Date:** 19 December 2026  
**Project:** Smart School Bus Safety / bus-safety

## 1. Scope
The window-monitoring contribution implements camera/video input (W1), configurable rectangular window regions (W2), human-pose extraction (W3), and visual/acoustic alert output (W7). It uses the team's existing domain rules and application interfaces without duplicating persistence, cooldown, or alert-level decisions. The final team integration and shared evaluation (W8/D8) remain team responsibilities.

## 2. Implementation
- `window_camera.py`: OpenCV video/camera source, frame timestamps, resource release.
- `window_config.py`: rectangular ROI selection, JSON configuration, image-size validation.
- `yolo_pose.py`: YOLO11 Nano Pose (`yolo11n-pose.pt`), COCO nose (0), left wrist (9), right wrist (10), confidence, and conversion to the agreed PoseFrame contract. A cache reuses inference for multiple windows in the same frame.
- `window_alert.py`: visual alert and asynchronous Windows system sound from the application's Alert.
- `scripts/run_window.py`: local demonstration using the original WindowMonitor; the detector does not decide danger.
- `tests/test_samer_window_adapters.py`: 17 additional automated tests using controlled substitutes.

## 3. Environment and automated tests
Dell Vostro 3520; Intel Core i7-1255U; 8 GB RAM; Windows 11 Pro 64-bit; Python 3.12.10; Git 2.56.1.windows.2. CPU inference was used by the script's default configuration. The presence/type of a discrete GPU has not been confirmed.

Baseline: 135 tests passed. After integration: 152 tests passed in 0.94 s on Samer's computer, including the 17 new tests. These tests validate code behavior and interfaces; they do not establish real-world model accuracy.

## 4. Laptop camera smoke test
Live display, keypoints and acoustic notification were observed; Samer confirmed hearing the notification. One completed run processed 412 frames with 2 critical alerts at 37.08 s and 58.80 s, 7.20 processing FPS. A second completed run processed 269 frames with 2 alerts at 9.36 s and 30.95 s, 8.05 processing FPS. These are demonstrations rather than labeled accuracy trials.

## 5. Video experiments
Six clips were recorded using parked passenger cars as a proxy for a bus window. The three angle clips were captured in daylight; the safe, head and cooldown clips were taken at night with artificial lighting. ROIs were calibrated separately for each viewpoint/clip. Frame timestamps refer to video time, not processing latency. Results below are from Samer's terminal output.

| Clip / scenario | Frames | Processing FPS | Expected alerts | Observed alerts | Alert video timestamps (s) | Assessment |
|---|---:|---:|---:|---:|---|---|
| Front (hand outside; front-oblique view) | 464 | 8.71 | 1 | 1 | 0.13 | Expected alert observed |
| Rear (hand outside; rear-oblique view) | 466 | 9.03 | 1 | 1 | 0.23 | Expected alert observed |
| Side (hand outside; lateral view) | 467 | 8.87 | 1 | 1 | 7.34 | Alert observed, later in clip |
| Safe (normal seated posture) | 381 | 8.65 | 0 | 0 | — | No false alert observed in this clip |
| Head (head moves outside) | 494 | 11.92 | 1 | 1 | 6.14 | Alert approximately during observed movement |
| Cooldown (initial ROI) | 981 | 11.15 | 2 if continuously detected for >20 s | 3 | 0.17, 20.17, 40.17 | Early/late alerts inconsistent with sampled safe frames |
| Cooldown (recalibrated ROI, repeat of same clip) | 981 | 12.07 | 2 if continuously detected for >20 s | 2 | 0.17, 20.17 | Late alert removed; early alert remains |

Totals for six distinct clips, using the recalibrated cooldown result: 3,253 frames; unweighted mean of per-clip processing rates = 9.88 FPS. The initial cooldown run is reported separately and not counted twice. No frame-level or event-level accuracy, precision or recall is claimed from these short experiments.

## 6. Findings and limitations
- Front-oblique is the provisional preferred view: the expected alert appeared earlier in that clip (0.13 s video time) than the rear-oblique (0.23 s) or side clip (7.34 s). The clips differ in viewpoint, visibility, and ROI; these times are not controlled hazard-onset-to-alert latencies, so this does not establish superior accuracy.
- The initial cooldown ROI included the seated person's nose and wrists inside the vehicle, visible in the screenshot. The resulting three alerts were spaced 20.00 s apart; narrowing the ROI reduced the total to two. The first alert at 0.17 s still precedes visible hand extension in sampled frames. This remains an apparent false positive and means the cooldown scenario is not fully passed, even though the repeat interval conforms to the policy.
- A 2D rectangular ROI cannot reliably establish whether a body part is physically outside the window in all perspectives. Partial body visibility, low light, occlusion, perspective and camera movement can cause false or missed detections. Recalibration on an already inspected clip is a development adjustment, not independent validation.
- Further evaluation needs independent clips at the same fixed camera position, labeled start/end of each event, brief excursions, hand on the inside edge, an outside passerby, empty window and varying lighting. Reuse fixed ROI for matched conditions. Record true/false/missed alerts.
- No testing on a moving school bus or children and no camera-health monitoring suitable for deployment has been established. This is an academic prototype, not a validated safety system.

## 7. Integration and reproduction
Merge the supplied additions into the team's checkout preserving directory structure; do not replace the existing domain or application code. Local JSON configurations are calibration examples only and should not be treated as deployment defaults. Video files and model weights are intentionally excluded from the code archive.

From the project root, using the team's Python virtual environment:
```powershell
python -m pip install -r requirements-window.txt
python -m pytest -q
python scripts/run_window.py --source test_media/front.mp4 --config config/front.json --calibrate
python scripts/run_window.py --source test_media/front.mp4 --config config/front.json
```
Supply the corresponding local test video and use the configuration matching its camera position/resolution. The YOLO weights are downloaded on first use if not already available. Press Q in the video display to stop cleanly; full-video runs print frames, alerts and processing FPS.
