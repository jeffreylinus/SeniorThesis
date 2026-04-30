"""
split_runs.py — Interactively split a session recording into runs.

Opens the session video in a GUI where you mark start/end frames for
each run segment.  On confirm, each segment is written to a new
runs/run_NNN/ folder with its own video, frame CSV, and IMU CSV.

Usage:
    python split_runs.py [session_dir]

    session_dir  defaults to "session_raw"

Controls:
    a / left arrow   Previous frame
    d / right arrow  Next frame
    PgUp / PgDn      Jump +/- 10 frames
    Home / End       Jump +/- 100 frames
    s                Mark current frame as segment START
    e                Mark current frame as segment END
    n                Save segment and begin next
    u                Undo (remove last saved segment)
    Enter            Confirm all segments and split
    q / ESC          Abort without splitting
"""

import csv
import os
import re
import sys

import cv2
import numpy as np

# ─── CONFIG ──────────────────────────────────────────────────
RUNS_DIR    = "runs"
SESSION_DIR = "session_raw"
# ─────────────────────────────────────────────────────────────


def next_run_number():
    """Return the next available run number."""
    if not os.path.isdir(RUNS_DIR):
        return 1
    existing = [
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and re.match(r"^run_\d+$", d)
    ]
    if not existing:
        return 1
    nums = [int(d.split("_")[1]) for d in existing]
    return max(nums) + 1


def load_frame_times(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append((int(row["frame_idx"]), float(row["pc_time"])))
            except (ValueError, KeyError):
                continue
    return rows


def load_imu(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            try:
                float(row["pc_time"])
                rows.append(row)
            except (ValueError, KeyError):
                continue
    return fieldnames, rows


# ─── INTERACTIVE SEGMENT PICKER ──────────────────────────────

def pick_segments(video_path):
    """Open a GUI to mark multiple run segments.  Returns list of (start, end) tuples."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    segments = []
    start_f = None
    end_f = None
    cur = 0

    WIN = "Split Runs"
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    def show(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            return
        disp = frame.copy()
        fh = disp.shape[0]
        fw = disp.shape[1]

        lines = [f"Frame {idx}/{total-1}   t={idx/fps:.2f}s"]
        if start_f is not None and end_f is not None:
            n = end_f - start_f + 1
            lines.append(f"Current: START={start_f}  END={end_f}  ({n} frames, {n/fps:.2f}s)")
        elif start_f is not None:
            lines.append(f"Current: START={start_f}  (press 'e' to set end)")
        else:
            lines.append("Press 's' to mark start of a segment")

        if segments:
            lines.append(f"Saved segments: {len(segments)}")

        for i, txt in enumerate(lines):
            cv2.putText(disp, txt, (10, 28 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

        bar = "s=start | e=end | n=save seg | u=undo | arrows/a,d=step | PgUp/PgDn=10 | Home/End=100 | Enter=split | q=abort"
        cv2.putText(disp, bar, (10, fh - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)

        # Timeline bar
        bw = fw - 20
        by = fh - 35
        cv2.rectangle(disp, (10, by), (10 + bw, by + 8), (80, 80, 80), -1)

        for s_start, s_end in segments:
            sx = int(10 + bw * s_start / max(total - 1, 1))
            ex = int(10 + bw * s_end / max(total - 1, 1))
            cv2.rectangle(disp, (sx, by), (ex, by + 8), (0, 200, 0), -1)

        if start_f is not None:
            sx = int(10 + bw * start_f / max(total - 1, 1))
            e_val = end_f if end_f is not None else idx
            ex = int(10 + bw * e_val / max(total - 1, 1))
            cv2.rectangle(disp, (sx, by), (ex, by + 8), (0, 200, 255), -1)

        cx = int(10 + bw * idx / max(total - 1, 1))
        cv2.line(disp, (cx, by - 3), (cx, by + 11), (0, 0, 255), 2)

        # Segment list overlay
        for i, (ss, se) in enumerate(segments):
            n = se - ss + 1
            txt = f"  Seg {i+1}: frames {ss}-{se} ({n}f, {n/fps:.1f}s)"
            y_pos = fh - 55 - (len(segments) - 1 - i) * 20
            cv2.putText(disp, txt, (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 0), 1, cv2.LINE_AA)

        cv2.imshow(WIN, disp)

    show(cur)

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q") or key == 27:
            cap.release()
            cv2.destroyWindow(WIN)
            return None

        elif key == 13:  # Enter
            if start_f is not None and end_f is not None:
                segments.append((start_f, end_f))
            if not segments:
                print("No segments marked. Aborting.")
                cap.release()
                cv2.destroyWindow(WIN)
                return None
            break

        elif key == ord("s"):
            start_f = cur
            end_f = None

        elif key == ord("e"):
            if start_f is not None:
                end_f = cur
                if end_f < start_f:
                    start_f, end_f = end_f, start_f

        elif key == ord("n"):
            if start_f is not None and end_f is not None:
                segments.append((start_f, end_f))
                print(f"  Saved segment {len(segments)}: frames {start_f}-{end_f}")
                start_f = None
                end_f = None

        elif key == ord("u"):
            if segments:
                removed = segments.pop()
                print(f"  Removed segment: frames {removed[0]}-{removed[1]}")

        elif key == ord("d") or key == 83:  # right
            cur = min(cur + 1, total - 1)
        elif key == ord("a") or key == 81:  # left
            cur = max(cur - 1, 0)
        elif key == 86:  # page down
            cur = min(cur + 10, total - 1)
        elif key == 85:  # page up
            cur = max(cur - 10, 0)
        elif key == 80:  # home
            cur = max(cur - 100, 0)
        elif key == 87:  # end
            cur = min(cur + 100, total - 1)

        show(cur)

    cap.release()
    cv2.destroyWindow(WIN)

    print(f"\n{len(segments)} segment(s) confirmed:")
    for i, (s, e) in enumerate(segments):
        n = e - s + 1
        print(f"  Segment {i+1}: frames {s}-{e}  ({n} frames, {n/fps:.2f}s)")

    return segments


# ─── SPLITTING LOGIC ─────────────────────────────────────────

def split_video(src_path, dst_path, start, end):
    """Re-encode frames [start, end] inclusive into a new video."""
    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_path, fourcc, fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(end - start + 1):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)

    cap.release()
    writer.release()


def split_frame_csv(src_path, dst_path, start, end):
    """Slice webcam_frames.csv to [start, end] and re-index from 0."""
    all_rows = load_frame_times(src_path)
    with open(dst_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "pc_time"])
        new_idx = 0
        for orig_idx, pc_time in all_rows:
            if start <= orig_idx <= end:
                w.writerow([new_idx, f"{pc_time:.6f}"])
                new_idx += 1


def split_imu_csv(src_path, dst_path, frame_csv_src, start, end):
    """Slice imu_log.csv to the time window of frames [start, end]."""
    frame_times = load_frame_times(frame_csv_src)
    time_map = {idx: t for idx, t in frame_times}

    if start not in time_map or end not in time_map:
        print(f"  WARNING: frame timestamps not found for range {start}-{end}, copying all IMU data")
        import shutil
        shutil.copy2(src_path, dst_path)
        return

    t_lo = time_map[start] - 0.05
    t_hi = time_map[end] + 0.05

    fieldnames, rows = load_imu(src_path)
    with open(dst_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            t = float(row["pc_time"])
            if t_lo <= t <= t_hi:
                w.writerow(row)


def main():
    session_dir = sys.argv[1] if len(sys.argv) > 1 else SESSION_DIR

    video_path = os.path.join(session_dir, "webcam_recording.mp4")
    frame_csv  = os.path.join(session_dir, "webcam_frames.csv")
    imu_csv    = os.path.join(session_dir, "imu_log.csv")

    if not os.path.exists(video_path):
        sys.exit(f"ERROR: {video_path} not found. Run capture_sync.py first.")
    if not os.path.exists(frame_csv):
        sys.exit(f"ERROR: {frame_csv} not found.")

    has_imu = os.path.exists(imu_csv)
    if not has_imu:
        print("NOTE: no imu_log.csv found, only video + frame CSV will be split.\n")

    segments = pick_segments(video_path)
    if segments is None:
        print("Aborted.")
        return

    os.makedirs(RUNS_DIR, exist_ok=True)
    run_num = next_run_number()

    print(f"\nSplitting into {len(segments)} run(s)...\n")

    for i, (start, end) in enumerate(segments):
        run_name = f"run_{run_num:03d}"
        run_path = os.path.join(RUNS_DIR, run_name)
        os.makedirs(run_path)

        print(f"  {run_name}: frames {start}-{end} ({end - start + 1} frames)")

        split_video(video_path, os.path.join(run_path, "webcam_recording.mp4"), start, end)
        split_frame_csv(frame_csv, os.path.join(run_path, "webcam_frames.csv"), start, end)

        if has_imu:
            split_imu_csv(imu_csv, os.path.join(run_path, "imu_log.csv"),
                          frame_csv, start, end)

        print(f"    -> {run_path}/")
        run_num += 1

    print(f"\nDone. Created {len(segments)} run(s) in {RUNS_DIR}/")
    print("Next: python process_all.py <run_name>")


if __name__ == "__main__":
    main()
