"""
capture_sync.py — Simultaneous webcam + IMU UDP capture.

Records one continuous session into session_raw/.  Use split_runs.py
afterwards to interactively cut the recording into individual runs.

Usage:
    python capture_sync.py

Press 'q' in the preview window (or Ctrl-C) to stop.

Outputs (inside session_raw/):
    imu_log.csv          — IMU samples with PC-arrival timestamps
    webcam_frames.csv    — Per-frame PC timestamps + frame index
    webcam_recording.mp4 — Raw webcam video
"""

import csv
import os
import socket
import threading
import time
import signal

import cv2

# ─── USER CONFIG ─────────────────────────────────────────────
UDP_LISTEN_PORT = 4210
WEBCAM_INDEX    = 0
WEBCAM_FPS      = 30
SHOW_PREVIEW    = True
SESSION_DIR     = "session_raw"
# ─────────────────────────────────────────────────────────────

stop_event = threading.Event()
imu_packet_count = 0
imu_lock = threading.Lock()


def imu_listener():
    global imu_packet_count
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", UDP_LISTEN_PORT))
    sock.settimeout(0.5)

    csv_path = os.path.join(SESSION_DIR, "imu_log.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pc_time", "esp_millis",
            "gyro_x", "gyro_y", "gyro_z",
            "accel_x", "accel_y", "accel_z",
        ])
        while not stop_event.is_set():
            try:
                data, _ = sock.recvfrom(256)
            except socket.timeout:
                continue
            pc_time = time.perf_counter()
            line = data.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 7:
                continue
            writer.writerow([f"{pc_time:.6f}"] + parts)
            with imu_lock:
                imu_packet_count += 1
    sock.close()


def webcam_capture():
    cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"ERROR: cannot open webcam index {WEBCAM_INDEX}")
        stop_event.set()
        return

    cap.set(cv2.CAP_PROP_FPS, WEBCAM_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or WEBCAM_FPS

    video_path = os.path.join(SESSION_DIR, "webcam_recording.mp4")
    frame_csv  = os.path.join(SESSION_DIR, "webcam_frames.csv")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vid_writer = cv2.VideoWriter(video_path, fourcc, actual_fps, (w, h))

    frame_idx = 0
    t0 = time.perf_counter()

    with open(frame_csv, "w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["frame_idx", "pc_time"])

        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            pc_time = time.perf_counter()
            csv_writer.writerow([frame_idx, f"{pc_time:.6f}"])
            vid_writer.write(frame)

            if SHOW_PREVIEW:
                disp = frame.copy()
                elapsed = pc_time - t0
                with imu_lock:
                    pkt = imu_packet_count
                imu_color = (0, 255, 0) if pkt > 0 else (0, 0, 255)
                cv2.putText(disp,
                    f"RECORDING  {elapsed:.1f}s   frame {frame_idx}  (q=stop)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(disp,
                    f"IMU: {pkt} packets" if pkt > 0 else "IMU: NO PACKETS (check WiFi!)",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    imu_color, 2, cv2.LINE_AA)
                cv2.imshow("Capture", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_event.set()
                    break

            frame_idx += 1

    cap.release()
    vid_writer.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()
    print(f"Webcam: saved {frame_idx} frames")


def main():
    os.makedirs(SESSION_DIR, exist_ok=True)

    signal.signal(signal.SIGINT, lambda *_: stop_event.set())

    imu_thread = threading.Thread(target=imu_listener, daemon=True)
    imu_thread.start()

    print(f"=== Session folder: {SESSION_DIR}/ ===")
    print(f"Listening for IMU on UDP port {UDP_LISTEN_PORT}")
    print(f"Recording webcam (index {WEBCAM_INDEX})...")
    print("Press 'q' or Ctrl-C to stop.\n")

    webcam_capture()
    stop_event.set()
    imu_thread.join(timeout=2)

    print(f"\nDone.  All outputs in: {SESSION_DIR}/")
    print(f"  webcam_recording.mp4")
    print(f"  webcam_frames.csv")
    print(f"  imu_log.csv")
    print(f"\nNext: python split_runs.py")


if __name__ == "__main__":
    main()
