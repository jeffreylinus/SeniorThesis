"""
generate_figures.py — Produce thesis-quality figures from processed runs.

Usage:
    python generate_figures.py              # all runs with ground truth
    python generate_figures.py run_003      # single run

Outputs PDF figures into  figures/  directory.

Figures generated
─────────────────
Per annotated run:
  fig_trajectory_<run>.pdf      — Tracked vs GT positions in world coords
  fig_pos_error_time_<run>.pdf  — Position error over time
  fig_rotation_<run>.pdf        — IMU cumulative angle vs unwrapped GT angle
  fig_spin_rate_<run>.pdf       — Instantaneous spin rate over time

Cross-run summaries (when multiple annotated runs exist):
  fig_pos_error_box.pdf         — Box plot of position error across runs
  fig_angle_error_box.pdf       — Box plot of angle error across runs
  fig_summary_table.pdf         — Summary statistics table
  fig_homography_quality.pdf    — ArUco marker count per frame across all runs
  fig_imu_sample_rate.pdf       — IMU sample rate distribution
  fig_spin_rate_all.pdf         — Spin rate profiles overlaid for all runs
"""

import csv
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

RUNS_DIR = "runs"
FIG_DIR = "figures"

# ── Thesis-friendly defaults ────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ================================================================
# DATA LOADING
# ================================================================

def load_merged(run_dir):
    """Return list of dicts from merged_data.csv."""
    path = os.path.join(run_dir, "merged_data.csv")
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            d = {}
            for k, v in row.items():
                try:
                    d[k] = float(v) if v != "" else None
                except ValueError:
                    d[k] = v
            d["frame_idx"] = int(d["frame_idx"])
            rows.append(d)
    return rows


def load_imu_raw(run_dir):
    """Return (pc_times, gyro_3col, accel_3col) arrays from imu_log.csv."""
    path = os.path.join(run_dir, "imu_log.csv")
    if not os.path.exists(path):
        return None, None, None
    t, g, a = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                t.append(float(row["pc_time"]))
                g.append([float(row["gyro_x"]), float(row["gyro_y"]), float(row["gyro_z"])])
                a.append([float(row["accel_x"]), float(row["accel_y"]), float(row["accel_z"])])
            except (ValueError, KeyError):
                continue
    return np.array(t), np.array(g), np.array(a)


def get_annotated_runs(only=None):
    """Return sorted list of run folder names that have ground_truth.csv."""
    if not os.path.isdir(RUNS_DIR):
        return []
    dirs = sorted(
        [d for d in os.listdir(RUNS_DIR)
         if re.match(r"^run_\d+$", d) and os.path.isdir(os.path.join(RUNS_DIR, d))],
        key=lambda d: int(d.split("_")[1]),
    )
    if only:
        dirs = [d for d in dirs if d == only]
    return [d for d in dirs if os.path.exists(os.path.join(RUNS_DIR, d, "ground_truth.csv"))
            and os.path.exists(os.path.join(RUNS_DIR, d, "merged_data.csv"))]


def get_all_processed_runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted(
        [d for d in os.listdir(RUNS_DIR)
         if re.match(r"^run_\d+$", d)
         and os.path.exists(os.path.join(RUNS_DIR, d, "merged_data.csv"))],
        key=lambda d: int(d.split("_")[1]),
    )


def unwrap_gt_angles(gt_angles):
    """Unwrap ground-truth angles (which wrap at ±180°) to be continuous."""
    unwrapped = np.array(gt_angles, dtype=float)
    for i in range(1, len(unwrapped)):
        diff = unwrapped[i] - unwrapped[i - 1]
        if diff > 180:
            unwrapped[i:] -= 360
        elif diff < -180:
            unwrapped[i:] += 360
    return unwrapped


# ================================================================
# PER-RUN FIGURES
# ================================================================

def fig_trajectory(run_name, rows, save_dir):
    """Tracked vs ground-truth ball position in world coordinates."""
    t_x = [r["world_x_m"] for r in rows if r["world_x_m"] is not None]
    t_y = [r["world_y_m"] for r in rows if r["world_y_m"] is not None]
    g_x = [r["gt_x_m"] for r in rows if r.get("gt_x_m") is not None]
    g_y = [r["gt_y_m"] for r in rows if r.get("gt_y_m") is not None]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(t_x, t_y, "b.-", markersize=4, linewidth=1, label="CV Tracked", alpha=0.7)
    if g_x:
        ax.plot(g_x, g_y, "rx", markersize=6, markeredgewidth=1.5, label="Ground Truth")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title(f"Ball Trajectory — {run_name}")
    ax.set_aspect("equal")
    ax.legend()
    path = os.path.join(save_dir, f"fig_trajectory_{run_name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_pos_error_time(run_name, rows, save_dir):
    """Position error (mm) vs time for annotated frames."""
    annotated = [(r["timestamp_sec"], r["pos_error_mm"])
                 for r in rows
                 if r.get("pos_error_mm") is not None]
    if not annotated:
        return None
    t, e = zip(*annotated)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(t, e, "o-", color="steelblue", markersize=4, linewidth=1)
    ax.axhline(np.mean(e), color="coral", linestyle="--", linewidth=1,
               label=f"Mean = {np.mean(e):.2f} mm")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (mm)")
    ax.set_title(f"Position Error Over Time — {run_name}")
    ax.legend()
    ax.set_ylim(bottom=0)
    path = os.path.join(save_dir, f"fig_pos_error_time_{run_name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_rotation(run_name, rows, save_dir):
    """IMU cumulative angle vs unwrapped GT angle over time."""
    all_t = [r["timestamp_sec"] for r in rows]
    imu_angle = [r["spin_angle_deg"] for r in rows if r.get("spin_angle_deg") is not None]
    imu_t = [r["timestamp_sec"] for r in rows if r.get("spin_angle_deg") is not None]

    gt_frames = [(r["timestamp_sec"], r["gt_angle_deg"])
                 for r in rows if r.get("gt_angle_deg") is not None]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    if imu_angle:
        ax.plot(imu_t, imu_angle, "b-", linewidth=1.2, label="IMU (cumulative)")

    if gt_frames:
        gt_t, gt_a = zip(*gt_frames)
        gt_unwrapped = unwrap_gt_angles(list(gt_a))
        ax.plot(gt_t, gt_unwrapped, "rx-", markersize=5, linewidth=0.8,
                markeredgewidth=1.5, label="GT (unwrapped)")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Rotation Angle (deg)")
    ax.set_title(f"Rotation: IMU vs Ground Truth — {run_name}")
    ax.legend()
    path = os.path.join(save_dir, f"fig_rotation_{run_name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_spin_rate(run_name, rows, save_dir):
    """Instantaneous spin rate over time."""
    data = [(r["timestamp_sec"], r["spin_rate_rad_s"])
            for r in rows if r.get("spin_rate_rad_s") is not None]
    if not data:
        return None
    t, sr = zip(*data)
    sr_dps = [s * 180 / math.pi for s in sr]

    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(t, sr, "b-", linewidth=1, label="rad/s")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Spin Rate (rad/s)", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(t, sr_dps, "r-", linewidth=0, alpha=0)  # invisible, just for axis
    ax2.set_ylabel("Spin Rate (deg/s)", color="gray")
    ax2.tick_params(axis="y", labelcolor="gray")
    y1_lo, y1_hi = ax1.get_ylim()
    ax2.set_ylim(y1_lo * 180 / math.pi, y1_hi * 180 / math.pi)

    ax1.set_title(f"Spin Rate — {run_name}")
    path = os.path.join(save_dir, f"fig_spin_rate_{run_name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


# ================================================================
# CROSS-RUN FIGURES
# ================================================================

def fig_pos_error_box(all_errors, save_dir):
    """Box plot of position errors across runs."""
    labels = list(all_errors.keys())
    data = [all_errors[k] for k in labels]

    fig, ax = plt.subplots(figsize=(max(3, 0.8 * len(labels)), 3.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightsteelblue")
    ax.set_ylabel("Position Error (mm)")
    ax.set_title("Position Tracking Error by Run")
    ax.set_xlabel("Run")
    plt.xticks(rotation=45, ha="right")
    path = os.path.join(save_dir, "fig_pos_error_box.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_angle_error_box(all_errors, save_dir):
    """Box plot of angle errors across runs."""
    labels = list(all_errors.keys())
    data = [all_errors[k] for k in labels]

    fig, ax = plt.subplots(figsize=(max(3, 0.8 * len(labels)), 3.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightsalmon")
    ax.set_ylabel("Angle Error (deg)")
    ax.set_title("Rotation Measurement Error by Run")
    ax.set_xlabel("Run")
    plt.xticks(rotation=45, ha="right")
    path = os.path.join(save_dir, "fig_angle_error_box.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_summary_table(stats, save_dir):
    """Render a summary statistics table as a figure."""
    col_labels = [
        "Run", "Frames",
        "Pos MAE\n(mm)", "Pos RMSE\n(mm)", "Pos Max\n(mm)",
        "Ang MAE\n(deg)", "Ang RMSE\n(deg)", "Ang Max\n(deg)",
        "Peak Spin\n(rad/s)", "H pts\n(mean)",
    ]
    cell_text = []
    for s in stats:
        cell_text.append([
            s["run"],
            str(s["n_frames"]),
            f"{s['pos_mae']:.2f}" if s["pos_mae"] is not None else "—",
            f"{s['pos_rmse']:.2f}" if s["pos_rmse"] is not None else "—",
            f"{s['pos_max']:.2f}" if s["pos_max"] is not None else "—",
            f"{s['ang_mae']:.2f}" if s["ang_mae"] is not None else "—",
            f"{s['ang_rmse']:.2f}" if s["ang_rmse"] is not None else "—",
            f"{s['ang_max']:.2f}" if s["ang_max"] is not None else "—",
            f"{s['peak_spin']:.2f}" if s["peak_spin"] is not None else "—",
            f"{s['h_pts_mean']:.1f}",
        ])

    fig, ax = plt.subplots(figsize=(9, 0.4 * len(stats) + 1.2))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#D9E2F3")
    ax.set_title("Summary of Tracking and Rotation Accuracy", fontsize=12, pad=20)
    path = os.path.join(save_dir, "fig_summary_table.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_homography_quality(all_runs_data, save_dir):
    """ArUco marker corner count per frame across all runs."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for run_name, rows in all_runs_data.items():
        t = [r["timestamp_sec"] for r in rows]
        h = [r["homography_pts"] if r.get("homography_pts") is not None else 0 for r in rows]
        ax.plot(t, h, ".-", markersize=3, linewidth=0.8, label=run_name, alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Homography Point Count")
    ax.set_title("ArUco Marker Detection Quality")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    if len(all_runs_data) <= 8:
        ax.legend(fontsize=7, ncol=2)
    path = os.path.join(save_dir, "fig_homography_quality.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_imu_sample_rate(all_runs_dirs, save_dir):
    """Histogram of IMU sample intervals across all runs."""
    all_dt = []
    for run_dir in all_runs_dirs:
        t, _, _ = load_imu_raw(run_dir)
        if t is not None and len(t) > 1:
            dt = np.diff(t) * 1000  # ms
            all_dt.extend(dt.tolist())

    if not all_dt:
        return None
    all_dt = np.array(all_dt)
    all_dt = all_dt[all_dt < 50]  # clip outliers for display

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(all_dt, bins=50, color="steelblue", edgecolor="white", linewidth=0.5)
    median_dt = np.median(all_dt)
    ax.axvline(median_dt, color="coral", linestyle="--", linewidth=1.2,
               label=f"Median = {median_dt:.2f} ms ({1000/median_dt:.0f} Hz)")
    ax.set_xlabel("Sample Interval (ms)")
    ax.set_ylabel("Count")
    ax.set_title("IMU Sample Rate Distribution")
    ax.legend()
    path = os.path.join(save_dir, "fig_imu_sample_rate.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_spin_rate_all(all_runs_data, save_dir):
    """Overlay spin rate profiles for all processed runs."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for run_name, rows in all_runs_data.items():
        data = [(r["timestamp_sec"], r["spin_rate_rad_s"])
                for r in rows if r.get("spin_rate_rad_s") is not None]
        if data:
            t, sr = zip(*data)
            ax.plot(t, sr, linewidth=1, label=run_name, alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Spin Rate (rad/s)")
    ax.set_title("Spin Rate Profiles Across Runs")
    if len(all_runs_data) <= 8:
        ax.legend(fontsize=7, ncol=2)
    path = os.path.join(save_dir, "fig_spin_rate_all.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_angle_error_vs_tilt(all_runs_data, all_runs_dirs, save_dir):
    """Scatter plot of angle error vs estimated ball tilt."""
    tilts, ang_errs, labels = [], [], []
    for run_name, rows in all_runs_data.items():
        run_dir = os.path.join(RUNS_DIR, run_name)
        t_imu, _, accel = load_imu_raw(run_dir)
        if t_imu is None or len(t_imu) < 2:
            continue
        frame_times = np.array([r["timestamp_sec"] + t_imu[0] for r in rows])
        real_frame_t = np.array([float(rows[0].get("pc_time", t_imu[0]))] +
                                [float(r.get("pc_time", 0)) for r in rows[1:]])

        a_mag = np.linalg.norm(accel, axis=1)
        a_mag = np.clip(a_mag, 1e-6, None)
        tilt_rad = np.arccos(np.clip(np.max(np.abs(accel), axis=1) / a_mag, -1, 1))
        tilt_deg = np.degrees(tilt_rad)
        tilt_interp = np.interp(real_frame_t, t_imu, tilt_deg)

        for i, r in enumerate(rows):
            ae = r.get("angle_error_cal_deg") if r.get("angle_error_cal_deg") is not None else r.get("angle_error_deg")
            if ae is not None and i < len(tilt_interp):
                tilts.append(tilt_interp[i])
                ang_errs.append(ae)

    if not tilts:
        return None

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(tilts, ang_errs, s=20, alpha=0.6, color="steelblue", edgecolors="none")
    ax.set_xlabel("Estimated Ball Tilt (deg)")
    ax.set_ylabel("Rotation Error (deg)")
    ax.set_title("Rotation Error vs Ball Tilt")
    path = os.path.join(save_dir, "fig_angle_error_vs_tilt.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_pos_error_histogram(all_pos_errors, save_dir):
    """Histogram of all position errors pooled across runs."""
    pooled = []
    for errs in all_pos_errors.values():
        pooled.extend(errs)
    if not pooled:
        return None

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(pooled, bins=20, color="steelblue", edgecolor="white", linewidth=0.5)
    mean_e = np.mean(pooled)
    ax.axvline(mean_e, color="coral", linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_e:.2f} mm")
    ax.set_xlabel("Position Error (mm)")
    ax.set_ylabel("Count")
    ax.set_title(f"Position Error Distribution (n={len(pooled)})")
    ax.legend()
    path = os.path.join(save_dir, "fig_pos_error_histogram.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


# ================================================================
# MAIN
# ================================================================

def _get_ang_err(r):
    v = r.get("angle_error_cal_deg")
    return v if v is not None else r.get("angle_error_deg")


def compute_stats(run_name, rows):
    pos_errs = [r["pos_error_mm"] for r in rows if r.get("pos_error_mm") is not None]
    ang_errs = [_get_ang_err(r) for r in rows if _get_ang_err(r) is not None]
    spin_rates = [abs(r["spin_rate_rad_s"]) for r in rows if r.get("spin_rate_rad_s") is not None]
    h_pts = [r["homography_pts"] for r in rows if r.get("homography_pts") is not None]

    pe = np.array(pos_errs) if pos_errs else None
    ae = np.array(ang_errs) if ang_errs else None

    return dict(
        run=run_name,
        n_frames=len(rows),
        pos_mae=float(pe.mean()) if pe is not None else None,
        pos_rmse=float(np.sqrt((pe**2).mean())) if pe is not None else None,
        pos_max=float(pe.max()) if pe is not None else None,
        ang_mae=float(ae.mean()) if ae is not None else None,
        ang_rmse=float(np.sqrt((ae**2).mean())) if ae is not None else None,
        ang_max=float(ae.max()) if ae is not None else None,
        peak_spin=float(max(spin_rates)) if spin_rates else None,
        h_pts_mean=float(np.mean(h_pts)) if h_pts else 0,
    )


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    os.makedirs(FIG_DIR, exist_ok=True)

    annotated_runs = get_annotated_runs(only)
    all_processed = get_all_processed_runs()

    if not all_processed:
        sys.exit("No processed runs found.  Run process_all.py first.")

    print(f"Processed runs:  {len(all_processed)}")
    print(f"Annotated runs:  {len(annotated_runs)}")
    print(f"Output folder:   {FIG_DIR}/\n")

    generated = []

    # ── Load all processed run data ──────────────────────────────
    all_runs_data = {}
    for run_name in all_processed:
        run_dir = os.path.join(RUNS_DIR, run_name)
        all_runs_data[run_name] = load_merged(run_dir)

    # ── Per-run figures (annotated runs only) ────────────────────
    all_pos_errors = {}
    all_ang_errors = {}
    all_stats = []

    for run_name in annotated_runs:
        print(f"  {run_name}: generating per-run figures ...")
        rows = all_runs_data[run_name]

        generated.append(fig_trajectory(run_name, rows, FIG_DIR))
        p = fig_pos_error_time(run_name, rows, FIG_DIR)
        if p:
            generated.append(p)
        generated.append(fig_rotation(run_name, rows, FIG_DIR))
        p = fig_spin_rate(run_name, rows, FIG_DIR)
        if p:
            generated.append(p)

        pe = [r["pos_error_mm"] for r in rows if r.get("pos_error_mm") is not None]
        ae = [_get_ang_err(r) for r in rows if _get_ang_err(r) is not None]
        if pe:
            all_pos_errors[run_name] = pe
        if ae:
            all_ang_errors[run_name] = ae

        all_stats.append(compute_stats(run_name, rows))

    # ── Stats for non-annotated runs (no error metrics, but spin/homography) ─
    for run_name in all_processed:
        if run_name not in [s["run"] for s in all_stats]:
            rows = all_runs_data[run_name]
            all_stats.append(compute_stats(run_name, rows))

    all_stats.sort(key=lambda s: s["run"])

    # ── Cross-run figures ────────────────────────────────────────
    print("\n  Generating cross-run figures ...")

    if len(all_pos_errors) >= 1:
        generated.append(fig_pos_error_box(all_pos_errors, FIG_DIR))
        generated.append(fig_pos_error_histogram(all_pos_errors, FIG_DIR))
    if len(all_ang_errors) >= 1:
        generated.append(fig_angle_error_box(all_ang_errors, FIG_DIR))

    generated.append(fig_summary_table(all_stats, FIG_DIR))
    generated.append(fig_homography_quality(all_runs_data, FIG_DIR))

    all_dirs = [os.path.join(RUNS_DIR, r) for r in all_processed]
    p = fig_imu_sample_rate(all_dirs, FIG_DIR)
    if p:
        generated.append(p)

    generated.append(fig_spin_rate_all(all_runs_data, FIG_DIR))

    p = fig_angle_error_vs_tilt(
        {k: all_runs_data[k] for k in annotated_runs},
        all_dirs, FIG_DIR)
    if p:
        generated.append(p)

    # ── Summary ──────────────────────────────────────────────────
    generated = [g for g in generated if g is not None]
    print(f"\n{'='*50}")
    print(f"Generated {len(generated)} figures in {FIG_DIR}/:")
    for g in generated:
        print(f"  {g}")

    # Print aggregate stats for easy copy-paste into thesis
    if all_pos_errors:
        pooled_pe = []
        for v in all_pos_errors.values():
            pooled_pe.extend(v)
        pe = np.array(pooled_pe)
        print(f"\n--- Aggregate Position Error (n={len(pe)}) ---")
        print(f"  MAE:    {pe.mean():.2f} mm")
        print(f"  RMSE:   {np.sqrt((pe**2).mean()):.2f} mm")
        print(f"  Median: {np.median(pe):.2f} mm")
        print(f"  Max:    {pe.max():.2f} mm")
        print(f"  Std:    {pe.std():.2f} mm")

    if all_ang_errors:
        pooled_ae = []
        for v in all_ang_errors.values():
            pooled_ae.extend(v)
        ae = np.array(pooled_ae)
        print(f"\n--- Aggregate Rotation Error (n={len(ae)}) ---")
        print(f"  MAE:    {ae.mean():.2f} deg")
        print(f"  RMSE:   {np.sqrt((ae**2).mean()):.2f} deg")
        print(f"  Median: {np.median(ae):.2f} deg")
        print(f"  Max:    {ae.max():.2f} deg")
        print(f"  Std:    {ae.std():.2f} deg")


if __name__ == "__main__":
    main()
