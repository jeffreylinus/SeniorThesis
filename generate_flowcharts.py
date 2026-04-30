"""
generate_flowcharts.py — Produce thesis-quality flowchart figures.

Outputs:
    figures/fig_flowchart_acquisition.pdf
    figures/fig_flowchart_processing.pdf
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = "figures"

# ── Styling ──────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_HW      = "#4472C4"   # hardware blocks
C_SW      = "#548235"   # software / processing
C_DATA    = "#ED7D31"   # data files
C_OUTPUT  = "#7030A0"   # final outputs
C_SYNC    = "#BF0000"   # sync / clock
C_BG      = "#F2F2F2"   # group background
C_TEXT    = "white"
C_TEXT_D  = "black"


def box(ax, cx, cy, w, h, label, color, text_color=C_TEXT, fontsize=8,
        style="round,pad=0.02", alpha=1.0, bold=False):
    x0, y0 = cx - w/2, cy - h/2
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle=style,
        facecolor=color, edgecolor="black", linewidth=0.8, alpha=alpha,
        zorder=3,
    )
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(cx, cy, label, ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight=weight, zorder=4,
            linespacing=1.3)
    return patch


def arrow(ax, x0, y0, x1, y1, label="", color="black", style="-|>",
          lw=1.0, label_side="above"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, color=color,
        linewidth=lw, mutation_scale=12,
        shrinkA=2, shrinkB=2, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        offset = 0.12 if label_side == "above" else -0.12
        if abs(x1 - x0) > abs(y1 - y0):
            ax.text(mx, my + offset, label, ha="center", va="center",
                    fontsize=7, color="gray", style="italic", zorder=5)
        else:
            ax.text(mx + 0.15, my, label, ha="left", va="center",
                    fontsize=7, color="gray", style="italic", zorder=5)


def region(ax, x0, y0, w, h, label="", color=C_BG):
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.05",
        facecolor=color, edgecolor="gray", linewidth=0.5,
        linestyle="--", alpha=0.4, zorder=0,
    )
    ax.add_patch(patch)
    if label:
        ax.text(x0 + 0.08, y0 + h - 0.08, label, fontsize=7,
                color="gray", fontstyle="italic", zorder=1)


# ================================================================
# FLOWCHART 1: DATA ACQUISITION & SYNCHRONIZATION
# ================================================================

def flowchart_acquisition():
    fig, ax = plt.subplots(figsize=(7, 8.5))
    ax.set_xlim(-0.5, 7)
    ax.set_ylim(-0.5, 9)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title("Data Acquisition and Synchronization",
                 fontsize=13, fontweight="bold", pad=15)

    # ── Hardware layer ───────────────────────────────────────
    region(ax, -0.3, 7.0, 6.8, 1.8, "Hardware", "#D6E4F0")

    box(ax, 1.5, 8.1, 2.2, 0.6,
        "ICM-20948 IMU\n(gyro + accel)", C_HW, fontsize=8)
    box(ax, 1.5, 7.4, 2.2, 0.4,
        "ESP32-S3", C_HW, fontsize=8)
    box(ax, 5.0, 7.75, 2.0, 0.7,
        "USB Webcam\n(640×480 @ 30 fps)", C_HW, fontsize=8)

    arrow(ax, 1.5, 7.8, 1.5, 7.6, "I²C (400 kHz)")

    # ── Wireless / wired transport ───────────────────────────
    region(ax, -0.3, 5.8, 6.8, 1.0, "Transport")

    box(ax, 1.5, 6.3, 2.2, 0.5,
        "WiFi UDP\n~200 Hz", C_HW, text_color=C_TEXT, fontsize=8)
    box(ax, 5.0, 6.3, 2.0, 0.5,
        "USB\n30 fps", C_HW, text_color=C_TEXT, fontsize=8)

    arrow(ax, 1.5, 7.2, 1.5, 6.55, "UDP packets")
    arrow(ax, 5.0, 7.4, 5.0, 6.55, "video frames")

    # ── PC capture ───────────────────────────────────────────
    region(ax, -0.3, 3.8, 6.8, 1.8, "PC — capture_sync.py", "#E2EFDA")

    box(ax, 1.5, 4.95, 2.2, 0.5,
        "UDP Listener\n(imu_listener thread)", C_SW, fontsize=8)
    box(ax, 5.0, 4.95, 2.0, 0.5,
        "OpenCV Capture\n(webcam_capture)", C_SW, fontsize=8)

    arrow(ax, 1.5, 6.05, 1.5, 5.2)
    arrow(ax, 5.0, 6.05, 5.0, 5.2)

    box(ax, 3.25, 4.2, 2.4, 0.45,
        "time.perf_counter()\nPC monotonic clock", C_SYNC, fontsize=8, bold=True)

    arrow(ax, 2.4, 4.2, 1.5, 4.6, "", "gray", lw=0.7)
    arrow(ax, 4.1, 4.2, 5.0, 4.6, "", "gray", lw=0.7)

    # ── Session raw output ───────────────────────────────────
    region(ax, -0.3, 2.2, 6.8, 1.3, "session_raw/", "#FFF2CC")

    box(ax, 1.0, 2.85, 1.5, 0.45,
        "imu_log.csv", C_DATA, text_color=C_TEXT_D, fontsize=8)
    box(ax, 3.25, 2.85, 1.8, 0.45,
        "webcam_frames.csv", C_DATA, text_color=C_TEXT_D, fontsize=8)
    box(ax, 5.5, 2.85, 1.8, 0.45,
        "webcam_recording\n.mp4", C_DATA, text_color=C_TEXT_D, fontsize=8)

    arrow(ax, 1.5, 4.7, 1.0, 3.1)
    arrow(ax, 5.0, 4.7, 3.25, 3.1)
    arrow(ax, 5.0, 4.7, 5.5, 3.1)

    # ── Split runs ───────────────────────────────────────────
    box(ax, 3.25, 1.7, 2.4, 0.5,
        "split_runs.py\n(interactive GUI)", C_SW, fontsize=8)

    arrow(ax, 1.0, 2.62, 2.3, 1.95)
    arrow(ax, 3.25, 2.62, 3.25, 1.95)
    arrow(ax, 5.5, 2.62, 4.2, 1.95)

    # ── Individual runs ──────────────────────────────────────
    region(ax, 0.3, -0.2, 5.9, 1.2, "runs/run_NNN/", "#FFF2CC")

    box(ax, 1.3, 0.4, 1.4, 0.4,
        "imu_log.csv", C_DATA, text_color=C_TEXT_D, fontsize=7.5)
    box(ax, 3.25, 0.4, 1.6, 0.4,
        "webcam_frames\n.csv", C_DATA, text_color=C_TEXT_D, fontsize=7)
    box(ax, 5.2, 0.4, 1.6, 0.4,
        "webcam_recording\n.mp4", C_DATA, text_color=C_TEXT_D, fontsize=7)

    arrow(ax, 3.25, 1.45, 1.3, 0.65)
    arrow(ax, 3.25, 1.45, 3.25, 0.65)
    arrow(ax, 3.25, 1.45, 5.2, 0.65)

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(FIG_DIR, f"fig_flowchart_acquisition.{ext}")
        fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
        print(f"  {path}")
    plt.close(fig)


# ================================================================
# FLOWCHART 2: PROCESSING PIPELINE
# ================================================================

def flowchart_processing():
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-1, 11)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title("Post-Processing Pipeline",
                 fontsize=13, fontweight="bold", pad=15)

    # ── Input files ──────────────────────────────────────────
    region(ax, -0.2, 9.3, 8.2, 1.3, "Input (runs/run_NNN/)", "#FFF2CC")

    box(ax, 1.2, 9.9, 1.6, 0.45,
        "webcam_recording\n.mp4", C_DATA, text_color=C_TEXT_D, fontsize=7.5)
    box(ax, 3.75, 9.9, 1.7, 0.45,
        "webcam_frames\n.csv", C_DATA, text_color=C_TEXT_D, fontsize=7.5)
    box(ax, 6.3, 9.9, 1.4, 0.45,
        "imu_log.csv", C_DATA, text_color=C_TEXT_D, fontsize=7.5)

    # ── CV pipeline (left branch) ────────────────────────────
    region(ax, -0.2, 5.5, 4.3, 3.6, "Computer Vision Pipeline", "#D6E4F0")

    box(ax, 1.8, 8.6, 2.4, 0.5,
        "ArUco Detection\n(cv2.aruco, 8 markers)", C_SW, fontsize=8)
    arrow(ax, 1.2, 9.65, 1.2, 8.85)
    arrow(ax, 3.75, 9.65, 2.5, 8.85)

    box(ax, 1.8, 7.8, 2.4, 0.5,
        "Homography (RANSAC)\nimage → world coords", C_SW, fontsize=8)
    arrow(ax, 1.8, 8.35, 1.8, 8.05)

    box(ax, 1.8, 7.0, 2.4, 0.5,
        "HSV Segmentation\n+ Morphology", C_SW, fontsize=8)
    arrow(ax, 1.2, 9.65, 0.8, 7.25, "", "gray", lw=0.6)

    box(ax, 1.8, 6.2, 2.4, 0.5,
        "Disc Detection\n(contour + circularity)", C_SW, fontsize=8)
    arrow(ax, 1.8, 6.75, 1.8, 6.45)

    # ── IMU pipeline (right branch) ──────────────────────────
    region(ax, 4.4, 5.5, 3.8, 3.6, "IMU Pipeline", "#FCE4D6")

    box(ax, 6.0, 8.6, 2.5, 0.5,
        "Load Gyro + Accel\n(× correction factor)", C_SW, fontsize=8)
    arrow(ax, 6.3, 9.65, 6.0, 8.85)

    box(ax, 6.0, 7.8, 2.5, 0.5,
        "Gravity Estimation\nĝ = a / ||a||", C_SW, fontsize=8)
    arrow(ax, 6.0, 8.35, 6.0, 8.05)

    box(ax, 6.0, 7.0, 2.5, 0.5,
        "Spin Rate Projection\nω_spin = ω · ĝ", C_SW, fontsize=8)
    arrow(ax, 6.0, 7.55, 6.0, 7.25)

    box(ax, 6.0, 6.2, 2.5, 0.5,
        "Trapezoidal Integration\nθ(t) = ∫ ω_spin dt", C_SW, fontsize=8)
    arrow(ax, 6.0, 6.75, 6.0, 6.45)

    # ── Merge ────────────────────────────────────────────────
    box(ax, 1.8, 5.2, 2.4, 0.5,
        "Perspective Transform\npixel → world (m)", C_SW, fontsize=8)
    arrow(ax, 1.8, 5.95, 1.8, 5.45)
    arrow(ax, 1.8, 7.55, 1.8, 5.45, "", "gray", lw=0.6)

    box(ax, 6.0, 5.2, 2.5, 0.5,
        "Interpolate to\nFrame Timestamps", C_SW, fontsize=8)
    arrow(ax, 6.0, 5.95, 6.0, 5.45)
    arrow(ax, 3.75, 9.65, 6.0, 5.45, "", "gray", lw=0.5)

    # ── Merge point ──────────────────────────────────────────
    box(ax, 4.0, 4.2, 4.2, 0.55,
        "Merge: Position + Spin per Frame", C_SW, fontsize=9, bold=True)
    arrow(ax, 1.8, 4.95, 2.8, 4.48)
    arrow(ax, 6.0, 4.95, 5.2, 4.48)

    # ── Ground truth comparison ──────────────────────────────
    region(ax, 0.5, 2.2, 7.2, 1.5, "Error Analysis", "#E8D5E8")

    box(ax, 2.0, 3.2, 2.2, 0.5,
        "Ground Truth\n(manual annotation)", C_OUTPUT, fontsize=8)

    box(ax, 5.5, 3.2, 2.4, 0.5,
        "Error Computation\npos (mm), angle (deg)", C_OUTPUT, fontsize=8)
    arrow(ax, 3.1, 3.2, 4.3, 3.2)
    arrow(ax, 4.0, 3.93, 5.5, 3.45)

    box(ax, 3.75, 2.5, 2.4, 0.4,
        "Offset Calibration\n(align at first frame)", C_SYNC, fontsize=7.5)
    arrow(ax, 4.0, 3.93, 3.75, 2.75, "", "gray", lw=0.6)
    arrow(ax, 3.75, 2.3, 5.5, 2.95, "", "gray", lw=0.6)

    # ── Output files ─────────────────────────────────────────
    region(ax, -0.2, -0.6, 8.2, 1.8, "Output", "#FFF2CC")

    box(ax, 1.2, 0.6, 2.0, 0.5,
        "processed_output\n.mp4", C_DATA, text_color=C_TEXT_D, fontsize=7.5)
    box(ax, 3.75, 0.6, 1.8, 0.5,
        "merged_data\n.csv", C_DATA, text_color=C_TEXT_D, fontsize=7.5)
    box(ax, 6.3, 0.6, 1.8, 0.5,
        "error_report\n.csv", C_DATA, text_color=C_TEXT_D, fontsize=7.5)

    arrow(ax, 4.0, 3.93, 1.2, 0.85)
    arrow(ax, 4.0, 3.93, 3.75, 0.85)
    arrow(ax, 5.5, 2.95, 6.3, 0.85)

    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(FIG_DIR, f"fig_flowchart_processing.{ext}")
        fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
        print(f"  {path}")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating flowcharts ...")
    flowchart_acquisition()
    flowchart_processing()
    print("Done.")
