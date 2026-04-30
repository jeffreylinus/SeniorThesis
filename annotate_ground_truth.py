"""
annotate_ground_truth.py — Manual frame-by-frame annotation tool.

Usage:
    python annotate_ground_truth.py [run_name]

    run_name  e.g. "run_001".  Omit to use the most recent run.

Controls:
    LEFT-CLICK   on the ball centre to mark its pixel position.
    DRAG         from the centre outward to set the rotation angle
                 (angle of the line, measured CCW from right = 0 deg).
    RIGHT-CLICK  to clear the annotation for the current frame.
    Arrow keys / a,d   step one frame.
    PgUp / PgDn        jump 10 frames.
    's'                save progress (also auto-saves on exit).
    'q' / ESC          quit and save.

Output (inside runs/<run_name>/):
    ground_truth.csv — frame_idx, pixel_x, pixel_y,
                       world_x_m, world_y_m, angle_deg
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

# ─── USER CONFIG ─────────────────────────────────────────────
RUNS_DIR       = "runs"
MARKER_CONFIG  = "marker_config.json"
RANSAC_THRESH  = 3.0
MIN_H_CORNERS  = 8
TILT_WARN_DEG  = 10  # show warning when tilt exceeds this
# ─────────────────────────────────────────────────────────────


def resolve_run(arg=None):
    if arg:
        p = os.path.join(RUNS_DIR, arg)
        if not os.path.isdir(p):
            sys.exit(f"ERROR: run folder not found: {p}")
        return p
    if not os.path.isdir(RUNS_DIR):
        sys.exit(f"ERROR: {RUNS_DIR}/ does not exist.")
    dirs = [
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and re.match(r"^run_\d+$", d)
    ]
    if not dirs:
        sys.exit(f"ERROR: no run folders in {RUNS_DIR}/")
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


ARUCO_DICT_ID, MARKER_SIZE_M, MARKER_TOPLEFTS_M = load_marker_config(MARKER_CONFIG)

WIN = "Annotate Ground Truth"

annotations = {}
current_frame_idx = 0
total_frames = 0
frames_cache = {}
cap = None
run_dir = ""
output_csv = ""
tilt_per_frame = None  # array of tilt angles in degrees, or None if no IMU

drag_start = None
drag_end = None
needs_redraw = True


def load_imu_tilt(imu_csv, frame_csv):
    """Load IMU accel data & frame timestamps, return tilt angle per frame."""
    if not os.path.exists(imu_csv) or not os.path.exists(frame_csv):
        return None

    imu_t, accel = [], []
    with open(imu_csv, newline="") as f:
        for row in csv.DictReader(f):
            try:
                imu_t.append(float(row["pc_time"]))
                accel.append([float(row["accel_x"]),
                              float(row["accel_y"]),
                              float(row["accel_z"])])
            except (ValueError, KeyError):
                continue
    if len(imu_t) < 2:
        return None
    imu_t = np.array(imu_t)
    accel = np.array(accel)

    frame_t = []
    with open(frame_csv, newline="") as f:
        for row in csv.DictReader(f):
            try:
                frame_t.append(float(row["pc_time"]))
            except (ValueError, KeyError):
                continue
    if not frame_t:
        return None
    frame_t = np.array(frame_t)

    # Compute tilt at each IMU sample: angle between accel and pure gravity
    G = 9.80665
    tilt_imu = np.zeros(len(imu_t))
    for i in range(len(imu_t)):
        a = accel[i]
        a_mag = np.linalg.norm(a)
        if a_mag < 1e-6:
            continue
        cos_tilt = min(1.0, abs(a_mag) / G)
        # Tilt = angle between gravity vector and measured accel direction
        # When flat, accel ≈ (0, 0, G), so one component dominates
        # More robust: tilt = acos(|az| / |a|) but we don't know which axis is "up"
        # Use: tilt = acos(max_component / mag) — the dominant axis is closest to gravity
        dominant = max(abs(a[0]), abs(a[1]), abs(a[2]))
        cos_angle = min(1.0, dominant / a_mag)
        tilt_imu[i] = math.degrees(math.acos(cos_angle))

    # Interpolate to frame timestamps
    return np.interp(frame_t, imu_t, tilt_imu)


def marker_corners(x_tl, y_tl, size):
    return np.array([
        [x_tl, y_tl], [x_tl + size, y_tl],
        [x_tl + size, y_tl - size], [x_tl, y_tl - size],
    ], dtype=np.float32)


def compute_homography(frame):
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None or len(ids) == 0:
        return None, corners, ids
    img_pts, wld_pts = [], []
    for det, mid in zip(corners, ids.flatten().tolist()):
        if mid not in MARKER_TOPLEFTS_M:
            continue
        img_pts.append(det.reshape(4, 2).astype(np.float32))
        wld_pts.append(marker_corners(*MARKER_TOPLEFTS_M[mid], MARKER_SIZE_M))
    if not img_pts or len(np.concatenate(img_pts)) < 4:
        return None, corners, ids
    H, _ = cv2.findHomography(
        np.concatenate(img_pts), np.concatenate(wld_pts),
        cv2.RANSAC, RANSAC_THRESH)
    n = len(np.concatenate(img_pts))
    return (H if n >= MIN_H_CORNERS else None), corners, ids


def px_to_world(H, px, py):
    if H is None:
        return None, None
    p = np.array([[[px, py]]], dtype=np.float32)
    w = cv2.perspectiveTransform(p, H)
    return float(w[0, 0, 0]), float(w[0, 0, 1])


def get_frame(idx):
    if idx in frames_cache:
        return frames_cache[idx]
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok:
        frames_cache[idx] = frame
    return frame if ok else None


def draw():
    frame = get_frame(current_frame_idx)
    if frame is None:
        return

    disp = frame.copy()
    H, corners, ids = compute_homography(frame)
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(disp, corners, ids)

    ann = annotations.get(current_frame_idx)
    if ann:
        cx, cy = int(ann["px"]), int(ann["py"])
        cv2.circle(disp, (cx, cy), 7, (0, 255, 0), 2)
        cv2.circle(disp, (cx, cy), 2, (0, 255, 0), -1)
        if ann.get("angle_deg") is not None:
            a = math.radians(ann["angle_deg"])
            ex = int(cx + 50 * math.cos(a))
            ey = int(cy - 50 * math.sin(a))
            cv2.arrowedLine(disp, (cx, cy), (ex, ey), (0, 255, 0), 2, tipLength=0.25)

    if drag_start and drag_end:
        cv2.circle(disp, drag_start, 5, (0, 200, 255), -1)
        cv2.arrowedLine(disp, drag_start, drag_end, (0, 200, 255), 2, tipLength=0.2)
        dx = drag_end[0] - drag_start[0]
        dy = -(drag_end[1] - drag_start[1])
        angle = math.degrees(math.atan2(dy, dx))
        cv2.putText(disp, f"{angle:.1f} deg", (drag_end[0]+10, drag_end[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    status = f"[{os.path.basename(run_dir)}]  Frame {current_frame_idx}/{total_frames-1}"
    if ann:
        status += f"   pos=({ann['px']:.1f}, {ann['py']:.1f})"
        if ann.get("wx") is not None:
            status += f"   world=({ann['wx']:.4f}, {ann['wy']:.4f})"
        if ann.get("angle_deg") is not None:
            status += f"   angle={ann['angle_deg']:.1f} deg"
    else:
        status += "   (no annotation)"

    cv2.putText(disp, status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(disp, status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)

    # Tilt indicator
    if tilt_per_frame is not None and current_frame_idx < len(tilt_per_frame):
        tilt = tilt_per_frame[current_frame_idx]
        if tilt <= TILT_WARN_DEG:
            tilt_color = (0, 200, 0)
            tilt_label = "OK"
        else:
            tilt_color = (0, 0, 255)
            tilt_label = "SKIP"
        tilt_txt = f"Tilt: {tilt:.1f} deg ({tilt_label})"
        tw = disp.shape[1]
        cv2.putText(disp, tilt_txt, (tw - 280, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, tilt_color, 2, cv2.LINE_AA)

    bar = f"{len(annotations)} annotated | arrows=nav | click=pos | drag=angle | n=next unannotated | s=save | q=quit"
    cv2.putText(disp, bar, (10, disp.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow(WIN, disp)


def mouse_cb(event, x, y, flags, param):
    global drag_start, drag_end, needs_redraw

    if event == cv2.EVENT_LBUTTONDOWN:
        drag_start = (x, y)
        drag_end = None
        needs_redraw = True

    elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
        if drag_start:
            drag_end = (x, y)
            needs_redraw = True

    elif event == cv2.EVENT_LBUTTONUP:
        if drag_start:
            frame = get_frame(current_frame_idx)
            H, _, _ = compute_homography(frame) if frame is not None else (None, None, None)
            px, py = drag_start
            angle_deg = None
            if drag_end:
                dx = drag_end[0] - drag_start[0]
                dy = -(drag_end[1] - drag_start[1])
                if math.hypot(dx, dy) > 8:
                    angle_deg = math.degrees(math.atan2(dy, dx))
            wx, wy = px_to_world(H, px, py) if H is not None else (None, None)
            annotations[current_frame_idx] = dict(
                px=px, py=py, wx=wx, wy=wy, angle_deg=angle_deg)
            drag_start = None
            drag_end = None
            needs_redraw = True

    elif event == cv2.EVENT_RBUTTONDOWN:
        if current_frame_idx in annotations:
            del annotations[current_frame_idx]
            needs_redraw = True


def save_csv():
    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "pixel_x", "pixel_y",
                     "world_x_m", "world_y_m", "angle_deg"])
        for idx in sorted(annotations.keys()):
            a = annotations[idx]
            w.writerow([
                idx,
                f"{a['px']:.3f}",
                f"{a['py']:.3f}",
                f"{a['wx']:.6f}" if a.get("wx") is not None else "",
                f"{a['wy']:.6f}" if a.get("wy") is not None else "",
                f"{a['angle_deg']:.4f}" if a.get("angle_deg") is not None else "",
            ])
    print(f"Saved {len(annotations)} annotations to {output_csv}")


def load_existing():
    if not os.path.exists(output_csv):
        return
    with open(output_csv, newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["frame_idx"])
                px = float(row["pixel_x"])
                py = float(row["pixel_y"])
                wx = float(row["world_x_m"]) if row.get("world_x_m") else None
                wy = float(row["world_y_m"]) if row.get("world_y_m") else None
                ad = float(row["angle_deg"])  if row.get("angle_deg")  else None
                annotations[idx] = dict(px=px, py=py, wx=wx, wy=wy, angle_deg=ad)
            except (ValueError, KeyError):
                continue
    print(f"Loaded {len(annotations)} existing annotations from {output_csv}")


def main():
    global cap, current_frame_idx, total_frames, needs_redraw
    global run_dir, output_csv, tilt_per_frame

    arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_dir = resolve_run(arg)
    output_csv = os.path.join(run_dir, "ground_truth.csv")
    video_path = os.path.join(run_dir, "webcam_recording.mp4")
    imu_csv    = os.path.join(run_dir, "imu_log.csv")
    frame_csv  = os.path.join(run_dir, "webcam_frames.csv")

    print(f"=== Annotating run: {run_dir} ===")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Opened {video_path}: {total_frames} frames")

    tilt_per_frame = load_imu_tilt(imu_csv, frame_csv)
    if tilt_per_frame is not None:
        print(f"IMU tilt loaded ({len(tilt_per_frame)} frames, "
              f"warn threshold: {TILT_WARN_DEG} deg)")
    else:
        print("No IMU data — tilt indicator disabled")

    load_existing()

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, mouse_cb)
    draw()

    while True:
        if needs_redraw:
            draw()
            needs_redraw = False

        key = cv2.waitKey(30) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("s"):
            save_csv()
        elif key == 83 or key == ord("d"):
            if current_frame_idx < total_frames - 1:
                current_frame_idx += 1
                needs_redraw = True
        elif key == 81 or key == ord("a"):
            if current_frame_idx > 0:
                current_frame_idx -= 1
                needs_redraw = True
        elif key == ord("n"):
            # Jump to next un-annotated frame (skipping tilted frames if IMU available)
            found = False
            for i in range(current_frame_idx + 1, total_frames):
                if i in annotations:
                    continue
                if tilt_per_frame is not None and i < len(tilt_per_frame):
                    if tilt_per_frame[i] > TILT_WARN_DEG:
                        continue
                current_frame_idx = i
                found = True
                break
            if not found:
                print("No more un-annotated (low-tilt) frames ahead.")
            needs_redraw = True
        elif key == 85:
            current_frame_idx = max(0, current_frame_idx - 10)
            needs_redraw = True
        elif key == 86:
            current_frame_idx = min(total_frames - 1, current_frame_idx + 10)
            needs_redraw = True

    save_csv()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
