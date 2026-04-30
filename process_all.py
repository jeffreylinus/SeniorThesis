"""
process_all.py — Unified post-processing pipeline.

Usage:
    python process_all.py [run_name]

    run_name  e.g. "run_001".  Omit to use the most recent run.

Runs ArUco homography + HSV disc tracking on the full video, integrates
IMU gyroscope data (if present) for rotation angles, and writes an
annotated video + merged CSV into the run folder.

Inputs  (from runs/<run_name>/):
    webcam_recording.mp4, webcam_frames.csv, imu_log.csv,
    ground_truth.csv (optional)

Outputs (into runs/<run_name>/):
    processed_output.mp4, merged_data.csv, error_report.csv (if GT exists)
"""

import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# ============================================================
# USER CONFIG
# ============================================================

RUNS_DIR         = "runs"
MARKER_CONFIG    = "marker_config.json"
CALIBRATION_FILE = None

# Tracking disc HSV thresholds (calibrated from cover_example.mp4)
HSV_LOWER = np.array([4, 100, 120], dtype=np.uint8)
HSV_UPPER = np.array([15, 255, 255], dtype=np.uint8)

MIN_BLOB_AREA_PX   = 50
MAX_BLOB_AREA_PX   = 500000
MORPH_KERNEL_SIZE   = 5

MIN_MARKER_CORNERS  = 8
RANSAC_REPROJ_THRESH_PX = 3.0

USE_TEMPORAL_TRACKING = True
MAX_JUMP_PX = 150.0

# Gyro correction: firmware bug wrote GYRO_CONFIG=0x06 (±2000 dps) but used
# ±1000 dps scale factor (32.8 LSB/dps), halving all gyro values.  Set to
# 2.0 for data recorded before the fix; set to 1.0 for correctly-configured
# firmware (GYRO_CONFIG=0x04).
GYRO_CORRECTION_FACTOR = 2.0


# ============================================================
# RESOLVE RUN DIR
# ============================================================

def resolve_run(arg=None):
    """Return the full path to the run folder."""
    if arg:
        p = os.path.join(RUNS_DIR, arg)
        if not os.path.isdir(p):
            sys.exit(f"ERROR: run folder not found: {p}")
        return p
    if not os.path.isdir(RUNS_DIR):
        sys.exit(f"ERROR: {RUNS_DIR}/ does not exist. Run split_runs.py first.")
    dirs = [
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and re.match(r"^run_\d+$", d)
    ]
    if not dirs:
        sys.exit(f"ERROR: no run folders found in {RUNS_DIR}/")
    latest = sorted(dirs, key=lambda d: int(d.split("_")[1]))[-1]
    return os.path.join(RUNS_DIR, latest)


def load_marker_config(path):
    with open(path) as f:
        cfg = json.load(f)
    aruco_id = getattr(cv2.aruco, cfg["aruco_dict"])
    marker_size = cfg["marker_size_m"]
    toplefts = {}
    for mid_str, info in cfg["markers"].items():
        toplefts[int(mid_str)] = (info["top_left_x_m"], info["top_left_y_m"])
    return aruco_id, marker_size, toplefts


# ============================================================
# BALL TRACKING HELPERS
# ============================================================

def load_calibration(path):
    data = np.load(path)
    return data["camera_matrix"], data["dist_coeffs"]


def marker_world_corners(x_tl, y_tl, size):
    return np.array([
        [x_tl,        y_tl],
        [x_tl + size, y_tl],
        [x_tl + size, y_tl - size],
        [x_tl,        y_tl - size],
    ], dtype=np.float32)


def build_homography(corners, ids, marker_toplefts, marker_size):
    if ids is None or len(ids) == 0:
        return None, 0
    img_pts, wld_pts = [], []
    for det, mid in zip(corners, ids.flatten().tolist()):
        if mid not in marker_toplefts:
            continue
        img_pts.append(det.reshape(4, 2).astype(np.float32))
        wld_pts.append(marker_world_corners(*marker_toplefts[mid], marker_size))
    if not img_pts:
        return None, 0
    img_pts = np.concatenate(img_pts)
    wld_pts = np.concatenate(wld_pts)
    if len(img_pts) < 4:
        return None, len(img_pts)
    H, _ = cv2.findHomography(img_pts, wld_pts, cv2.RANSAC, RANSAC_REPROJ_THRESH_PX)
    return H, len(img_pts)


def mask_ball(frame_bgr):
    blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
    k = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def contour_centroid(cnt):
    M = cv2.moments(cnt)
    if abs(M["m00"]) < 1e-9:
        return None
    return (M["m10"] / M["m00"], M["m01"] / M["m00"])


def detect_ball(mask, prev_xy=None):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_BLOB_AREA_PX or area > MAX_BLOB_AREA_PX:
            continue
        c = contour_centroid(cnt)
        if c is None:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        perim = cv2.arcLength(cnt, True)
        circ = 4.0 * math.pi * area / (perim * perim) if perim > 1e-9 else 0.0
        candidates.append(dict(contour=cnt, area=area, centroid=c,
                               bbox=(x, y, w, h), circularity=circ))
    if not candidates:
        return None
    if USE_TEMPORAL_TRACKING and prev_xy is not None:
        nearby = []
        for c in candidates:
            d = math.hypot(c["centroid"][0] - prev_xy[0], c["centroid"][1] - prev_xy[1])
            if d <= MAX_JUMP_PX:
                nearby.append((d - 30*c["circularity"] - 0.0005*c["area"], c))
        if nearby:
            nearby.sort(key=lambda t: t[0])
            return nearby[0][1]
    candidates.sort(key=lambda c: (c["circularity"], c["area"]), reverse=True)
    return candidates[0]


def img_to_world(H, pt):
    p = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
    return tuple(cv2.perspectiveTransform(p, H)[0, 0].tolist())


# ============================================================
# IMU HELPERS
# ============================================================

def load_imu(path):
    pc, gy, ac = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                pc.append(float(row["pc_time"]))
                gy.append([float(row["gyro_x"]), float(row["gyro_y"]), float(row["gyro_z"])])
                ac.append([float(row["accel_x"]), float(row["accel_y"]), float(row["accel_z"])])
            except (ValueError, KeyError):
                continue
    gyro = np.array(gy) * GYRO_CORRECTION_FACTOR
    return np.array(pc), gyro, np.array(ac)


def load_frame_times(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append((int(row["frame_idx"]), float(row["pc_time"])))
            except (ValueError, KeyError):
                continue
    return rows


def extract_spin(t, gyro, accel):
    """Extract vertical (top-spin) angular velocity and cumulative angle.

    Uses the accelerometer to estimate gravity direction in the body frame,
    then projects the gyro vector onto it to get the spin rate around the
    vertical axis.

    Returns (spin_rate, spin_angle) — both 1-D arrays, same length as t.
    spin_rate in rad/s, spin_angle in degrees (cumulative from zero).
    """
    n = len(t)
    spin_rate = np.zeros(n)
    spin_angle = np.zeros(n)

    for i in range(n):
        a = accel[i]
        a_mag = np.linalg.norm(a)
        if a_mag < 1e-6:
            continue
        gravity_dir = a / a_mag
        spin_rate[i] = np.dot(gyro[i], gravity_dir)

    for i in range(1, n):
        dt = t[i] - t[i - 1]
        spin_angle[i] = spin_angle[i - 1] + 0.5 * (spin_rate[i - 1] + spin_rate[i]) * dt

    spin_angle = np.degrees(spin_angle)
    return spin_rate, spin_angle


def interp_to_1d(imu_t, data_1d, frame_t):
    return np.interp(frame_t, imu_t, data_1d)


def interp_to(imu_t, data, frame_t):
    out = np.empty((len(frame_t), 3))
    for ax in range(3):
        out[:, ax] = np.interp(frame_t, imu_t, data[:, ax])
    return out


# ============================================================
# GROUND TRUTH
# ============================================================

def load_ground_truth(path):
    gt = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["frame_idx"])
                x = float(row["world_x_m"]) if row.get("world_x_m") else None
                y = float(row["world_y_m"]) if row.get("world_y_m") else None
                a = float(row["angle_deg"])  if row.get("angle_deg")  else None
                gt[idx] = (x, y, a)
            except (ValueError, KeyError):
                continue
    return gt


# ============================================================
# DRAWING
# ============================================================

def put(frame, text, x, y, color=(0, 255, 0), scale=0.50):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2 if scale >= 0.5 else 1, cv2.LINE_AA)


def draw_overlay(frame, fidx, t, ball, H, h_pts,
                 spin_rate_f, spin_angle_f,
                 gt_entry, world_xy, angle_offset=None):
    if ball is not None:
        cx, cy = ball["centroid"]
        cv2.drawContours(frame, [ball["contour"]], -1, (0, 255, 255), 2)
        x, y, w, h = ball["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
        cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

    ly = 25
    put(frame, f"frame {fidx}   t={t:.3f}s", 10, ly)
    ly += 22
    put(frame, f"H pts={h_pts}  ok={'Y' if H is not None and h_pts >= MIN_MARKER_CORNERS else 'N'}", 10, ly)

    if world_xy:
        ly += 22
        put(frame, f"pos=({world_xy[0]:.4f}, {world_xy[1]:.4f}) m", 10, ly)

    if spin_rate_f is not None:
        ly += 22
        put(frame, f"spin={spin_rate_f:.2f} rad/s  angle={spin_angle_f:.1f} deg", 10, ly)

    if gt_entry is not None:
        ly += 22
        gx, gy_, ga = gt_entry
        parts = []
        if gx is not None and gy_ is not None:
            parts.append(f"pos=({gx:.4f},{gy_:.4f})")
        if ga is not None:
            parts.append(f"ang={ga:.1f}deg")
        if parts:
            put(frame, "GT: " + "  ".join(parts), 10, ly, color=(255, 200, 0))

        if world_xy and gx is not None and gy_ is not None:
            ly += 22
            pos_err = math.hypot(world_xy[0] - gx, world_xy[1] - gy_) * 1000
            put(frame, f"pos err = {pos_err:.1f} mm", 10, ly, color=(0, 200, 255))

        if ga is not None and spin_angle_f is not None:
            ly += 22
            if angle_offset is not None:
                sa_cal = spin_angle_f + angle_offset
                ang_err = abs((sa_cal - ga + 180) % 360 - 180)
                put(frame, f"rot err = {ang_err:.1f} deg (cal)", 10, ly, color=(0, 200, 255))
            else:
                ang_err = abs((spin_angle_f - ga + 180) % 360 - 180)
                put(frame, f"rot err = {ang_err:.1f} deg", 10, ly, color=(0, 200, 255))


# ============================================================
# MAIN
# ============================================================

def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_dir = resolve_run(arg)
    print(f"=== Processing run: {run_dir} ===\n")

    video_path = os.path.join(run_dir, "webcam_recording.mp4")
    frame_csv  = os.path.join(run_dir, "webcam_frames.csv")
    imu_csv    = os.path.join(run_dir, "imu_log.csv")
    gt_csv     = os.path.join(run_dir, "ground_truth.csv")
    out_video  = os.path.join(run_dir, "processed_output.mp4")
    out_csv    = os.path.join(run_dir, "merged_data.csv")

    if not os.path.exists(video_path):
        sys.exit(f"ERROR: video not found: {video_path}")

    ARUCO_DICT_ID, MARKER_SIZE_M, MARKER_TOPLEFTS_M = load_marker_config(MARKER_CONFIG)

    # --- Load frame timestamps ----------------------------------------
    frame_time_list = load_frame_times(frame_csv)
    if not frame_time_list:
        sys.exit(f"ERROR: no frame timestamps in {frame_csv}")
    frame_times = np.array([r[1] for r in frame_time_list])
    total_frames = len(frame_times)

    # --- Load IMU -----------------------------------------------------
    has_imu = os.path.exists(imu_csv)
    spin_rate_interp = spin_angle_interp = None
    if has_imu:
        imu_t, gyro_raw, accel_raw = load_imu(imu_csv)
        if len(imu_t) > 1:
            t_lo = frame_times[0]  - 0.05
            t_hi = frame_times[-1] + 0.05
            mask = (imu_t >= t_lo) & (imu_t <= t_hi)
            imu_t_sel  = imu_t[mask]
            gyro_sel   = gyro_raw[mask]
            accel_sel  = accel_raw[mask]

            if len(imu_t_sel) > 1:
                spin_rate, spin_angle = extract_spin(
                    imu_t_sel, gyro_sel, accel_sel)
                spin_rate_interp  = interp_to_1d(imu_t_sel, spin_rate,  frame_times)
                spin_angle_interp = interp_to_1d(imu_t_sel, spin_angle, frame_times)
                print(f"IMU: {len(imu_t_sel)} samples, "
                      f"span {imu_t_sel[-1]-imu_t_sel[0]:.2f}s")
            else:
                has_imu = False
                print("WARNING: <2 IMU samples, skipping IMU")
        else:
            has_imu = False
            print(f"WARNING: {imu_csv} has <2 samples, skipping IMU data")

    # --- Ground truth -------------------------------------------------
    gt = {}
    if os.path.exists(gt_csv):
        gt = load_ground_truth(gt_csv)
        print(f"Ground truth: {len(gt)} annotated frames")

    # --- Video setup --------------------------------------------------
    cam_mat = dist_co = None
    if CALIBRATION_FILE:
        cam_mat, dist_co = load_calibration(CALIBRATION_FILE)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_writer = cv2.VideoWriter(
        out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    detector   = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    prev_ball_xy = None

    # --- CSV output ---------------------------------------------------
    csv_file = open(out_csv, "w", newline="")
    csv_w = csv.writer(csv_file)
    csv_w.writerow([
        "frame_idx", "pc_time", "timestamp_sec",
        "pixel_x", "pixel_y", "world_x_m", "world_y_m",
        "homography_pts",
        "spin_rate_rad_s", "spin_angle_deg",
        "gt_x_m", "gt_y_m", "gt_angle_deg",
        "pos_error_mm", "angle_error_deg", "angle_error_cal_deg",
    ])

    pos_errors = []
    ang_errors = []
    ang_errors_cal = []
    gt_rows = []
    angle_offset = None  # calibrated at first frame with both GT and IMU angle

    print(f"\nProcessing {total_frames} frames ...")
    for fidx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break

        if cam_mat is not None:
            frame = cv2.undistort(frame, cam_mat, dist_co)

        corners, ids, _ = detector.detectMarkers(frame)
        H, h_pts = build_homography(corners, ids, MARKER_TOPLEFTS_M, MARKER_SIZE_M)
        h_ok = H is not None and h_pts >= MIN_MARKER_CORNERS

        bm = mask_ball(frame)
        ball = detect_ball(bm, prev_xy=prev_ball_xy)

        px = py = wx = wy = None
        world_xy = None
        if ball:
            px, py = ball["centroid"]
            prev_ball_xy = (px, py)
            if h_ok:
                wx, wy = img_to_world(H, (px, py))
                world_xy = (wx, wy)
        else:
            prev_ball_xy = None

        pc_time = frame_times[fidx]
        t_sec = fidx / fps

        sr = spin_rate_interp[fidx]  if has_imu and fidx < len(spin_rate_interp)  else None
        sa = spin_angle_interp[fidx] if has_imu and fidx < len(spin_angle_interp) else None

        gt_entry = gt.get(fidx)

        pos_err = ang_err = ang_err_cal = None
        if gt_entry:
            gx, gy_, ga = gt_entry
            if world_xy and gx is not None and gy_ is not None:
                pos_err = math.hypot(wx - gx, wy - gy_) * 1000
                pos_errors.append(pos_err)
            if ga is not None and sa is not None:
                ang_err = abs((sa - ga + 180) % 360 - 180)
                ang_errors.append(ang_err)
                if angle_offset is None:
                    angle_offset = ga - sa
                sa_cal = sa + angle_offset
                ang_err_cal = abs((sa_cal - ga + 180) % 360 - 180)
                ang_errors_cal.append(ang_err_cal)
            gt_rows.append(dict(
                frame=fidx, t=t_sec,
                gt_x=gx, gt_y=gy_, gt_angle=ga,
                tracked_x=wx, tracked_y=wy,
                imu_angle=sa,
                pos_err_mm=pos_err, ang_err_deg=ang_err,
                ang_err_cal_deg=ang_err_cal,
            ))

        dbg = frame.copy()
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(dbg, corners, ids)
        draw_overlay(dbg, fidx, t_sec, ball, H, h_pts,
                     sr, sa, gt_entry, world_xy, angle_offset)
        out_writer.write(dbg)

        def fmt(v, p=6):
            return "" if v is None else f"{v:.{p}f}"

        csv_w.writerow([
            fidx, f"{pc_time:.6f}", f"{t_sec:.6f}",
            fmt(px, 3), fmt(py, 3), fmt(wx), fmt(wy),
            h_pts,
            fmt(sr, 4) if sr is not None else "",
            fmt(sa, 4) if sa is not None else "",
            fmt(gt_entry[0]) if gt_entry and gt_entry[0] is not None else "",
            fmt(gt_entry[1]) if gt_entry and gt_entry[1] is not None else "",
            fmt(gt_entry[2], 4) if gt_entry and gt_entry[2] is not None else "",
            fmt(pos_err, 2) if pos_err is not None else "",
            fmt(ang_err, 2) if ang_err is not None else "",
            fmt(ang_err_cal, 2) if ang_err_cal is not None else "",
        ])

    cap.release()
    out_writer.release()
    csv_file.close()

    print(f"\nWrote {out_video}  ({total_frames} frames)")
    print(f"Wrote {out_csv}")

    # --- Error report (only frames with ground truth) -----------------
    if gt_rows:
        err_csv = os.path.join(run_dir, "error_report.csv")
        with open(err_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "frame_idx", "timestamp_sec",
                "gt_x_m", "gt_y_m", "gt_angle_deg",
                "tracked_x_m", "tracked_y_m", "imu_angle_deg",
                "pos_error_mm", "angle_error_deg", "angle_error_cal_deg",
            ])
            for r in gt_rows:
                def fv(v, p=6):
                    return "" if v is None else f"{v:.{p}f}"
                w.writerow([
                    r["frame"], f"{r['t']:.6f}",
                    fv(r["gt_x"]), fv(r["gt_y"]), fv(r["gt_angle"], 4),
                    fv(r["tracked_x"]), fv(r["tracked_y"]), fv(r["imu_angle"], 4),
                    fv(r["pos_err_mm"], 2), fv(r["ang_err_deg"], 2),
                    fv(r["ang_err_cal_deg"], 2),
                ])
        print(f"Wrote {err_csv}  ({len(gt_rows)} annotated frames)")

    if pos_errors:
        pe = np.array(pos_errors)
        print(f"\nPosition error (vs ground truth): "
              f"mean={pe.mean():.2f} mm, median={np.median(pe):.2f} mm, "
              f"max={pe.max():.2f} mm  (n={len(pe)})")
    if ang_errors:
        ae = np.array(ang_errors)
        print(f"Rotation error  (raw):        "
              f"mean={ae.mean():.2f} deg, median={np.median(ae):.2f} deg, "
              f"max={ae.max():.2f} deg  (n={len(ae)})")
    if ang_errors_cal:
        aec = np.array(ang_errors_cal)
        print(f"Rotation error  (calibrated): "
              f"mean={aec.mean():.2f} deg, median={np.median(aec):.2f} deg, "
              f"max={aec.max():.2f} deg  (n={len(aec)})")
    if angle_offset is not None:
        print(f"Angle offset (GT - IMU at first annotated frame): {angle_offset:.2f} deg")


if __name__ == "__main__":
    main()
