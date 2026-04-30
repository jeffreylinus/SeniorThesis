# Ball Tracking + IMU Workflow

## Overview

This project tracks a ball on a surface with ArUco markers using a
webcam.  A magenta disc is mounted on the ball for colour-based
position tracking, and an ESP32-S3 + ICM-20948 IMU provides wireless
rotation (angular velocity) data.

## Prerequisites

- Python 3.12 with `opencv-python` (or `opencv-contrib-python`) and `numpy`
- Arduino IDE with `Adafruit ICM20X`, `Adafruit Unified Sensor`, `Adafruit BusIO`
- Printed ArUco tile grid (4 US-Letter pages, see `marker_config.json`)

## Project Structure

```
Senior Thesis/
  marker_config.json            shared marker positions (edit after assembly)
  capture_sync.py               step 1 - record entire session
  split_runs.py                 step 2 - split session into runs
  process_all.py                step 3 - track, fuse, produce output video
  annotate_ground_truth.py      step 4 - annotate ground truth per frame
  run_all.py                    batch-process all pending runs
  generate_patch.py             generate magenta disc cover PDF
  test_positions.py             standalone ball tracker (legacy)
  imu_stream/imu_stream.ino     ESP32-S3 firmware
  imu_test/imu_test.ino         quick IMU serial verification
  sensor_i2c_addr/              I2C address scanner
  assets/                       old videos and debug images
  session_raw/                  raw session recording (overwritten each capture)
  runs/
    run_001/                    split from session, one per experiment
    run_002/
    ...
```

## Step 0: Setup

### ArUco Surface

Print the four tile PDFs and trim to remove printer margins.  Assemble
them in a 2x2 grid:

```
  Tile 0 (top-left)   |  Tile 1 (top-right)
  --------------------+---------------------
  Tile 2 (bottom-left)|  Tile 3 (bottom-right)
```

Measure the actual position of each marker's top-left corner from the
bottom-left corner of the assembled surface (in metres, x = right,
y = up).  Update `marker_config.json` with your measurements.

### ESP32-S3 Firmware

1. Open `imu_stream/imu_stream.ino` in Arduino IDE.
2. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `PC_IP` at the top.
3. Upload to the ESP32-S3.

### Magenta Tracking Disc

Run `python generate_patch.py` to create `ball_disc_cover.pdf`.
Print at 100% scale, cut a ~120 mm diameter circle, glue it onto a
rigid circular piece of cardboard, and mount centred on the ball.
The black radial line + dot serve as a visual rotation reference for
manual ground-truth annotation (the IMU is the sole automated
rotation source).

## Step 1: Record Session

```
python capture_sync.py
```

- Records webcam video and receives IMU data over UDP simultaneously
  into `session_raw/`.
- Both streams are timestamped with the same PC clock for alignment.
- Perform **all your runs** (experiments) in one continuous recording.
- Press **q** to stop when done.

Output files (in `session_raw/`):
- `webcam_recording.mp4` - raw video of the entire session
- `webcam_frames.csv` - per-frame PC timestamps
- `imu_log.csv` - IMU samples with PC timestamps

## Step 2: Split into Runs

```
python split_runs.py
```

Opens an interactive GUI to mark multiple run segments from the
session recording.

| Key | Action |
|---|---|
| **a** / left arrow | Previous frame |
| **d** / right arrow | Next frame |
| PgUp / PgDn | Jump 10 frames |
| Home / End | Jump 100 frames |
| **s** | Mark current frame as segment **start** |
| **e** | Mark current frame as segment **end** |
| **n** | Save current segment, begin next |
| **u** | Undo (remove last saved segment) |
| **Enter** | Confirm all segments and split |
| **q** / ESC | Abort |

A green bar at the bottom shows saved segments; an orange bar shows
the segment being edited.

Each confirmed segment creates a new `runs/run_NNN/` folder containing:
- `webcam_recording.mp4` - trimmed video for that run
- `webcam_frames.csv` - frame timestamps (re-indexed from 0)
- `imu_log.csv` - IMU data sliced to the run's time window

## Step 3: Process

```
python process_all.py run_001
```

Omit the run name to default to the most recent run.

The script processes the entire video in the run folder:
1. Runs ArUco homography detection + HSV magenta disc tracking.
2. If `imu_log.csv` exists, integrates gyroscope data for cumulative
   rotation angles (starting at zero from frame 0).
3. Interpolates IMU data onto video frame timestamps.
4. If `ground_truth.csv` exists, computes per-frame position and
   rotation errors.

Output files (in `runs/run_NNN/`):
- `processed_output.mp4` - annotated video with overlays
- `merged_data.csv` - one row per frame with all data
- `error_report.csv` - (only if ground truth exists) side-by-side
  comparison of annotated vs tracked values for every annotated frame

Console prints summary error statistics (mean, median, max).

## Step 4: Annotate Ground Truth

```
python annotate_ground_truth.py run_001
```

Opens the recorded video in an interactive annotation window.

### How to annotate

**You click directly on the video frame -- no manual coordinate input.**

| Action | How |
|---|---|
| Mark ball position | **Left-click** on the ball's centre |
| Mark rotation angle | **Click and drag** from the centre outward (angle of the line you draw, CCW from right = 0 degrees) |
| Clear annotation | **Right-click** on the frame |
| Navigate | Arrow keys or **a/d** (1 frame), PgUp/PgDn (10 frames) |
| Save | **s** (also auto-saves on quit) |
| Quit | **q** or ESC |

If ArUco markers are visible in the frame, the clicked pixel position is
automatically converted to world coordinates (metres) using the same
homography from `marker_config.json`.

Output: `ground_truth.csv` in the run folder.

### Get Error Report

After annotating, re-run processing to generate the comparison:

```
python process_all.py run_001
```

This picks up `ground_truth.csv` and outputs `error_report.csv` with
columns:

```
frame_idx, timestamp_sec,
gt_x_m, gt_y_m, gt_angle_deg,
tracked_x_m, tracked_y_m, imu_angle_deg,
pos_error_mm, angle_error_deg
```

## Batch Mode

```
python run_all.py           # process + annotate all pending runs
python run_all.py --status  # just show what's done / pending
```

For each run, `run_all.py` automatically:
1. Runs `process_all.py` if `processed_output.mp4` is missing
2. Launches `annotate_ground_truth.py` if `ground_truth.csv` is missing
3. Re-runs `process_all.py` if annotations exist but `error_report.csv` is missing

## Full Workflow Example

```bash
# 1. Record entire session (all runs in one go)
python capture_sync.py
#    --> session_raw/

# 2. Split into individual runs
python split_runs.py
#    --> runs/run_001/
#    --> runs/run_002/
#    --> runs/run_003/

# 3. Process each run
python process_all.py run_001
#    --> runs/run_001/processed_output.mp4
#    --> runs/run_001/merged_data.csv

# 4. Annotate ground truth on select frames
python annotate_ground_truth.py run_001
#    --> runs/run_001/ground_truth.csv

# 5. Re-process to get error report
python process_all.py run_001
#    --> runs/run_001/error_report.csv
#    --> prints: Position error mean=X.XX mm, Rotation error mean=X.XX deg
```

## Configuration Reference

### marker_config.json

Edit marker positions after assembling and measuring your printed tiles.
Each marker entry has:
- `label` - human-readable description of which tile/corner
- `top_left_x_m` - x distance (metres) from bottom-left of surface
- `top_left_y_m` - y distance (metres) from bottom-left of surface

### process_all.py / test_positions.py

HSV colour thresholds for tracking disc detection (calibrated from
`assets/cover_example.mp4`):
```python
HSV_LOWER = [4, 100, 120]
HSV_UPPER = [15, 255, 255]
```
Tune these if the disc colour doesn't match under your lighting.
