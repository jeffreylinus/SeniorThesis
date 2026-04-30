import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# USER CONFIG
# ============================================================

VIDEO_PATH = "assets/input_6.mp4"
OUTPUT_CSV = "ball_coordinates.csv"
DEBUG_VIDEO_PATH = "debug_output.mp4"   # set to None to disable

# Optional camera calibration file (.npz) with:
#   camera_matrix
#   dist_coeffs
CALIBRATION_FILE = None   # e.g. "camera_calibration.npz"

MARKER_CONFIG = "marker_config.json"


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

# Tracking disc HSV thresholds (calibrated from cover_example.mp4)
HSV_LOWER = np.array([4, 100, 120], dtype=np.uint8)
HSV_UPPER = np.array([15, 255, 255], dtype=np.uint8)

# Morphology and blob filtering
MIN_BLOB_AREA_PX = 50
MAX_BLOB_AREA_PX = 500000
MORPH_KERNEL_SIZE = 5

# Homography quality requirement
MIN_MARKER_CORNERS = 8   # 8 corners = 2 markers; use more if possible
RANSAC_REPROJ_THRESH_PX = 3.0

# If true, prefer the blob closest to previous detection
USE_TEMPORAL_TRACKING = True
MAX_JUMP_PX = 150.0



# ============================================================
# HELPERS
# ============================================================

def load_calibration(path):
    data = np.load(path)
    return data["camera_matrix"], data["dist_coeffs"]


def marker_world_corners_from_topleft(x_tl, y_tl, size):
    """
    Returns world-plane coordinates of the 4 marker corners in the same order
    OpenCV ArUco returns them:
      top-left, top-right, bottom-right, bottom-left

    Coordinate convention here:
      x -> right
      y -> up

    But image coordinates have y downward, so be careful in how you define
    your plane coordinates. This function assumes the marker is axis-aligned
    in the plane and extends downward in plane-y by -size.
    """
    return np.array([
        [x_tl,         y_tl],          # top-left
        [x_tl + size,  y_tl],          # top-right
        [x_tl + size,  y_tl - size],   # bottom-right
        [x_tl,         y_tl - size],   # bottom-left
    ], dtype=np.float32)


def build_homography_from_markers(corners, ids, marker_toplefts, marker_size):
    """
    Build image->plane homography using all detected marker corners whose IDs
    are present in marker_toplefts.
    """
    if ids is None or len(ids) == 0:
        return None, None, 0

    image_points = []
    world_points = []

    ids_flat = ids.flatten().tolist()

    for detected_corners, marker_id in zip(corners, ids_flat):
        if marker_id not in marker_toplefts:
            continue

        # detected_corners shape: (1, 4, 2)
        img_pts = detected_corners.reshape(4, 2).astype(np.float32)

        x_tl, y_tl = marker_toplefts[marker_id]
        wrd_pts = marker_world_corners_from_topleft(x_tl, y_tl, marker_size)

        image_points.append(img_pts)
        world_points.append(wrd_pts)

    if not image_points:
        return None, None, 0

    image_points = np.concatenate(image_points, axis=0)
    world_points = np.concatenate(world_points, axis=0)

    if len(image_points) < 4:
        return None, None, len(image_points)

    H_img_to_world, inlier_mask = cv2.findHomography(
        image_points,
        world_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_REPROJ_THRESH_PX
    )

    return H_img_to_world, inlier_mask, len(image_points)


def mask_blue_ball(frame_bgr, hsv_lower, hsv_upper, kernel_size):
    blur = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def contour_centroid(contour):
    M = cv2.moments(contour)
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

        centroid = contour_centroid(cnt)
        if centroid is None:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = 0.0
        if perimeter > 1e-9:
            circularity = 4.0 * math.pi * area / (perimeter * perimeter)

        candidates.append({
            "contour": cnt,
            "area": area,
            "centroid": centroid,
            "bbox": (x, y, w, h),
            "circularity": circularity,
        })

    if not candidates:
        return None

    if USE_TEMPORAL_TRACKING and prev_xy is not None:
        nearby = []
        for c in candidates:
            cx, cy = c["centroid"]
            d = math.hypot(cx - prev_xy[0], cy - prev_xy[1])
            if d <= MAX_JUMP_PX:
                score = d - 30.0 * c["circularity"] - 0.0005 * c["area"]
                nearby.append((score, c))
        if nearby:
            nearby.sort(key=lambda t: t[0])
            return nearby[0][1]

    candidates.sort(key=lambda c: (c["circularity"], c["area"]), reverse=True)
    return candidates[0]


def image_point_to_world(H_img_to_world, pt_xy):
    p = np.array([[[pt_xy[0], pt_xy[1]]]], dtype=np.float32)
    world = cv2.perspectiveTransform(p, H_img_to_world)
    return tuple(world[0, 0].tolist())


def draw_marker_debug(frame, corners, ids):
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)


def draw_ball_debug(frame, ball):
    if ball is None:
        return

    cx, cy = ball["centroid"]
    cnt = ball["contour"]
    x, y, w, h = ball["bbox"]

    cv2.drawContours(frame, [cnt], -1, (0, 255, 255), 2)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
    cv2.circle(frame, (int(round(cx)), int(round(cy))), 5, (0, 0, 255), -1)


def put_text(frame, text, x, y, color=(0, 255, 0)):
    cv2.putText(
        frame, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
    )


# ============================================================
# MAIN
# ============================================================

def main():
    video_path = Path(VIDEO_PATH)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    camera_matrix = None
    dist_coeffs = None
    if CALIBRATION_FILE is not None:
        camera_matrix, dist_coeffs = load_calibration(CALIBRATION_FILE)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    debug_writer = None
    if DEBUG_VIDEO_PATH is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        debug_writer = cv2.VideoWriter(DEBUG_VIDEO_PATH, fourcc, fps, (frame_w, frame_h))

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

    prev_ball_xy = None
    frame_idx = 0

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_idx",
            "timestamp_sec",
            "homography_ok",
            "num_homography_points",
            "marker_ids",
            "pixel_x",
            "pixel_y",
            "world_x_m",
            "world_y_m",
            "blob_area_px",
            "blob_circularity",
        ])

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_sec = frame_idx / fps

            if camera_matrix is not None and dist_coeffs is not None:
                frame_proc = cv2.undistort(frame, camera_matrix, dist_coeffs)
            else:
                frame_proc = frame.copy()

            corners, ids, _ = detector.detectMarkers(frame_proc)

            H_img_to_world, inlier_mask, num_h_points = build_homography_from_markers(
                corners, ids, MARKER_TOPLEFTS_M, MARKER_SIZE_M
            )

            homography_ok = H_img_to_world is not None and num_h_points >= MIN_MARKER_CORNERS

            mask = mask_blue_ball(frame_proc, HSV_LOWER, HSV_UPPER, MORPH_KERNEL_SIZE)
            ball = detect_ball(mask, prev_xy=prev_ball_xy)

            pixel_x = pixel_y = None
            world_x = world_y = None
            blob_area = None
            blob_circularity = None

            if ball is not None:
                pixel_x, pixel_y = ball["centroid"]
                blob_area = ball["area"]
                blob_circularity = ball["circularity"]
                prev_ball_xy = (pixel_x, pixel_y)

                if homography_ok:
                    world_x, world_y = image_point_to_world(H_img_to_world, (pixel_x, pixel_y))
            else:
                prev_ball_xy = None

            marker_ids_list = []
            if ids is not None:
                marker_ids_list = ids.flatten().tolist()

            writer.writerow([
                frame_idx,
                f"{timestamp_sec:.6f}",
                int(homography_ok),
                num_h_points,
                " ".join(map(str, marker_ids_list)),
                "" if pixel_x is None else f"{pixel_x:.3f}",
                "" if pixel_y is None else f"{pixel_y:.3f}",
                "" if world_x is None else f"{world_x:.6f}",
                "" if world_y is None else f"{world_y:.6f}",
                "" if blob_area is None else f"{blob_area:.3f}",
                "" if blob_circularity is None else f"{blob_circularity:.6f}",
            ])

            if debug_writer is not None:
                dbg = frame_proc.copy()
                draw_marker_debug(dbg, corners, ids)
                draw_ball_debug(dbg, ball)

                put_text(dbg, f"frame={frame_idx}", 20, 30)
                put_text(dbg, f"t={timestamp_sec:.3f}s", 20, 55)
                put_text(dbg, f"H_ok={homography_ok} pts={num_h_points}", 20, 80)

                if ball is not None:
                    put_text(dbg, f"px=({pixel_x:.1f}, {pixel_y:.1f})", 20, 105)
                if world_x is not None and world_y is not None:
                    put_text(dbg, f"world=({world_x:.4f}, {world_y:.4f}) m", 20, 130)

                debug_writer.write(dbg)

            frame_idx += 1

    cap.release()
    if debug_writer is not None:
        debug_writer.release()

    print(f"Done. Wrote {OUTPUT_CSV}")
    if DEBUG_VIDEO_PATH is not None:
        print(f"Wrote {DEBUG_VIDEO_PATH}")


if __name__ == "__main__":
    main()