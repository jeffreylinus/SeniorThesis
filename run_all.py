"""
run_all.py — Batch-process all runs that haven't been processed yet.

For each runs/run_NNN/ folder:
  1. If processed_output.mp4 is missing → runs process_all.py
  2. If ground_truth.csv is missing → launches annotate_ground_truth.py
  3. If ground_truth.csv exists but error_report.csv is missing
     → re-runs process_all.py to generate it

Usage:
    python run_all.py           process all pending runs
    python run_all.py --status  just show status of each run
"""

import os
import re
import subprocess
import sys

RUNS_DIR = "runs"
PYTHON   = sys.executable


def get_runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    dirs = [
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and re.match(r"^run_\d+$", d)
    ]
    return sorted(dirs, key=lambda d: int(d.split("_")[1]))


def run_status(run_name):
    p = os.path.join(RUNS_DIR, run_name)
    has_video     = os.path.exists(os.path.join(p, "webcam_recording.mp4"))
    has_processed = os.path.exists(os.path.join(p, "processed_output.mp4"))
    has_gt        = os.path.exists(os.path.join(p, "ground_truth.csv"))
    has_errors    = os.path.exists(os.path.join(p, "error_report.csv"))
    return dict(
        has_video=has_video,
        has_processed=has_processed,
        has_gt=has_gt,
        has_errors=has_errors,
    )


def print_status():
    runs = get_runs()
    if not runs:
        print("No runs found.")
        return

    print(f"{'Run':<12} {'Video':>6} {'Processed':>10} {'GT':>4} {'Errors':>7}  Status")
    print("-" * 65)
    for r in runs:
        s = run_status(r)
        status = []
        if not s["has_video"]:
            status.append("NO VIDEO")
        elif not s["has_processed"]:
            status.append("needs processing")
        elif not s["has_gt"]:
            status.append("needs annotation")
        elif not s["has_errors"]:
            status.append("needs re-process for errors")
        else:
            status.append("done")

        print(f"{r:<12} "
              f"{'Y' if s['has_video'] else '-':>6} "
              f"{'Y' if s['has_processed'] else '-':>10} "
              f"{'Y' if s['has_gt'] else '-':>4} "
              f"{'Y' if s['has_errors'] else '-':>7}  "
              f"{', '.join(status)}")


def main():
    if "--status" in sys.argv:
        print_status()
        return

    runs = get_runs()
    if not runs:
        print("No runs found. Run capture_sync.py + split_runs.py first.")
        return

    print(f"Found {len(runs)} run(s).\n")

    for r in runs:
        s = run_status(r)
        if not s["has_video"]:
            print(f"  {r}: no video, skipping")
            continue

        if not s["has_processed"]:
            print(f"\n=== Processing {r} ===")
            subprocess.run([PYTHON, "process_all.py", r])
            s = run_status(r)

        if not s["has_gt"]:
            print(f"\n=== Annotating {r} (close window when done) ===")
            subprocess.run([PYTHON, "annotate_ground_truth.py", r])
            s = run_status(r)

        if s["has_gt"] and not s["has_errors"]:
            print(f"\n=== Re-processing {r} for error report ===")
            subprocess.run([PYTHON, "process_all.py", r])

    print("\n=== Summary ===")
    print_status()


if __name__ == "__main__":
    main()
