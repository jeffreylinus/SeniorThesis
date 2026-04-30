# Methods Summary

This document provides a ready-to-adapt summary of the experimental methods,
suitable for inclusion in a senior thesis.  Edit and expand as needed.

---

## 1. System Overview

The measurement system consists of three subsystems operating in parallel:
(1) a monocular webcam for visual position tracking,
(2) a wireless inertial measurement unit (IMU) for rotational velocity
estimation, and (3) a manual annotation tool for ground-truth comparison.
All data streams are time-stamped with a common PC clock and synchronized
in post-processing.

## 2. Hardware

| Component | Specification |
|-----------|--------------|
| Camera | USB webcam, 640×480 @ 30 fps (DirectShow backend) |
| IMU | Adafruit ICM-20948 9-DoF (gyroscope ±250 °/s, accelerometer ±2 g) |
| Microcontroller | ESP32-S3, streaming over WiFi (UDP, ~200 Hz) |
| Tracking surface | 2×2 grid of US Letter pages with 8 ArUco markers (DICT_4X4_50, 40 mm) |
| Ball marker | Rigid circular disc with printed magenta surface and black radial line |

## 3. Position Tracking (Computer Vision)

### 3.1 Coordinate System Calibration

Eight ArUco markers (4×4_50 dictionary) are arranged on a planar surface with
known world coordinates (metres).  At each video frame, detected marker corners
are matched to their world positions and a homography matrix **H** is computed
via `cv2.findHomography` with RANSAC (reprojection threshold = 3.0 px).  A
minimum of 8 corner correspondences (from ≥2 markers) is required for a valid
homography.

### 3.2 Ball Detection

The ball carries a rigid disc covered in a printed magenta/salmon colour.
Detection uses HSV colour segmentation:

1. Gaussian blur (5×5 kernel) to reduce noise.
2. Convert to HSV colour space.
3. Threshold with calibrated bounds: H ∈ [4, 15], S ∈ [100, 255], V ∈ [120, 255].
4. Morphological opening then closing (5×5 kernel) to remove noise and fill gaps.
5. Contour extraction (`cv2.findContours`, external only).
6. Candidate filtering by area (50–500 000 px²) and circularity.
7. Temporal tracking: if a ball was detected in the previous frame, prefer the
   nearest candidate within 150 px, weighted by circularity and area.

The centroid of the winning contour (computed from image moments) is projected
to world coordinates via the homography:

$$\mathbf{p}_{world} = H \, \mathbf{p}_{pixel}$$

### 3.3 Metrics

Position accuracy is evaluated against manually annotated ground-truth
positions.  The reported metrics are:

- **Mean Absolute Error (MAE)**: average Euclidean distance between tracked
  and annotated positions.
- **Root Mean Square Error (RMSE)**: penalises larger deviations.
- **Maximum error**: worst-case single-frame deviation.

## 4. Rotation Measurement (IMU)

### 4.1 Data Acquisition

The ICM-20948 is read via raw I2C register access (bypassing the Adafruit
library to avoid pin-reassignment conflicts on ESP32-S3).  Each sample
contains 3-axis gyroscope (rad/s) and 3-axis accelerometer (m/s²) data.
Samples are packetised as ASCII CSV over UDP at approximately 200 Hz and
timestamped on the PC side with `time.perf_counter()`.

### 4.2 Vertical Spin Extraction

Because the ball may tilt during a throw, the raw 3-axis gyroscope vector
cannot be directly integrated for top-spin.  Instead, the accelerometer is
used to estimate the gravity direction in the body frame at each sample:

$$\hat{\mathbf{g}}_i = \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|}$$

The vertical (top-spin) component of the angular velocity is then the
projection of the gyroscope vector onto the gravity direction:

$$\omega_{spin,i} = \boldsymbol{\omega}_i \cdot \hat{\mathbf{g}}_i$$

The cumulative spin angle is obtained by trapezoidal integration:

$$\theta_k = \theta_{k-1} + \frac{\Delta t_k}{2}(\omega_{spin,k-1} + \omega_{spin,k})$$

### 4.3 Synchronisation

IMU samples and video frames are independently timestamped using the same PC
monotonic clock (`time.perf_counter`).  During post-processing, IMU-derived
spin rate and angle are linearly interpolated to the video frame timestamps
using `numpy.interp`.

### 4.4 Metrics

Rotation accuracy is evaluated by comparing the IMU cumulative spin angle to
the manually annotated visual angle of the disc marker:

- The annotated angle is measured as `atan2(Δy, Δx)` of a user-drawn line
  from disc centre to the radial marker.
- The IMU angle is cumulative from zero.  To compare, the shortest-arc angular
  distance is computed:

$$e_{angle} = |(\theta_{IMU} - \theta_{GT} + 180°) \bmod 360° - 180°|$$

**Note:** Because the IMU starts from an arbitrary reference (zero at the first
sample) while the ground-truth angle reflects the marker's absolute visual
orientation, the error includes a constant initial offset.  This offset
represents the starting angle of the marker line relative to horizontal,
not measurement drift.  For evaluating drift, compare the *change* in angle
over the run rather than absolute values.

Reported metrics: MAE, RMSE, and maximum error in degrees.

## 5. Ground-Truth Annotation

An interactive OpenCV GUI (`annotate_ground_truth.py`) allows frame-by-frame
annotation:

- **Position**: left-click on the ball centre to record pixel coordinates,
  transformed to world coordinates via the frame's homography.
- **Rotation**: click-and-drag from the disc centre toward the radial marker
  to record the visual angle (minimum 8 px drag required).
- **Tilt filtering**: IMU accelerometer data is used to estimate ball tilt at
  each frame.  Frames exceeding a configurable tilt threshold (default 10°)
  are flagged so the annotator can skip unreliable frames.

## 6. Experimental Protocol

1. **Setup**: Place the ArUco marker surface in the camera field of view.
   Power on the ESP32-S3 and connect to the same WiFi network as the PC.
2. **Capture**: Run `capture_sync.py` to record a continuous session of
   webcam video and IMU data into `session_raw/`.
3. **Split**: Run `split_runs.py` to interactively mark run boundaries and
   split the session into individual runs (`runs/run_NNN/`).
4. **Process**: Run `process_all.py` per run to produce tracked positions,
   spin data, and annotated video.
5. **Annotate**: Run `annotate_ground_truth.py` per run for manual position
   and angle annotation.
6. **Analyse**: Run `generate_figures.py` to produce publication-quality
   figures and aggregate statistics.

## 7. Software Dependencies

| Package | Purpose |
|---------|---------|
| Python 3.12 | Runtime |
| OpenCV (opencv-contrib-python) | ArUco detection, HSV segmentation, video I/O, GUI |
| NumPy | Array operations, interpolation |
| Matplotlib | Figure generation |
| Arduino IDE + Wire.h | ESP32-S3 firmware (raw I2C to ICM-20948) |

## 8. Key Figures for the Thesis

The `generate_figures.py` script produces the following figures:

| Figure | Description | Use in thesis |
|--------|-------------|---------------|
| `fig_trajectory_*.pdf` | Tracked vs GT position | Demonstrates position tracking accuracy |
| `fig_pos_error_time_*.pdf` | Position error over time | Shows error stability across a run |
| `fig_rotation_*.pdf` | IMU vs GT angle | Core comparison of rotation measurement |
| `fig_spin_rate_*.pdf` | Spin rate profile | Characterises ball dynamics |
| `fig_pos_error_box.pdf` | Cross-run position error box plot | Summary of position accuracy |
| `fig_angle_error_box.pdf` | Cross-run angle error box plot | Summary of rotation accuracy |
| `fig_pos_error_histogram.pdf` | Pooled position error distribution | Overall error characterisation |
| `fig_summary_table.pdf` | Statistics table | At-a-glance results |
| `fig_homography_quality.pdf` | Marker detection count over time | System reliability metric |
| `fig_imu_sample_rate.pdf` | IMU timing distribution | Validates sensor sample rate |
| `fig_spin_rate_all.pdf` | Overlaid spin profiles | Cross-run dynamics comparison |
| `fig_angle_error_vs_tilt.pdf` | Angle error vs tilt | Explains error source |
