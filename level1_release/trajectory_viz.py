import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple


def track_points(
    frame_paths: List[str],
    max_corners: int = 300,
    quality_level: float = 0.02,
    min_distance: int = 8,
) -> Tuple[Optional[List[np.ndarray]], Optional[np.ndarray]]:
    if len(frame_paths) < 2:
        return None, None

    img0 = cv2.imread(frame_paths[0])
    if img0 is None:
        return None, None

    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(gray0, maxCorners=max_corners,
                                   qualityLevel=quality_level, minDistance=min_distance)
    if pts is None or len(pts) < 10:
        return None, img0

    trajectories = [pts.copy()]
    prev_gray = gray0

    for path in frame_paths[1:]:
        img = cv2.imread(path)
        if img is None:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
        if next_pts is None:
            break
        pts = next_pts[status == 1].reshape(-1, 1, 2)
        if len(pts) < 5:
            break
        trajectories.append(pts.copy())
        prev_gray = gray

    return trajectories, img0


def draw_trajectory_overlay(frame_paths: List[str]) -> np.ndarray:
    result = track_points(frame_paths)
    if result is None:
        img = cv2.imread(frame_paths[0])
        return img if img is not None else np.zeros((1408, 1408, 3), dtype=np.uint8)

    trajectories, img0 = result
    if trajectories is None or len(trajectories) < 2:
        return img0 if img0 is not None else np.zeros((1408, 1408, 3), dtype=np.uint8)

    canvas = img0.copy()
    n_frames = len(trajectories)
    min_frames = min(len(t) for t in trajectories)
    traj_array = np.array([t[:min_frames].reshape(-1, 2) for t in trajectories])

    displacements = traj_array[:, -1] - traj_array[:, 0]
    motion_mag = np.linalg.norm(displacements, axis=1)
    if motion_mag.max() < 2:
        return canvas

    active_idx = np.where(motion_mag > np.percentile(motion_mag, 50))[0]
    if len(active_idx) < 3:
        active_idx = np.argsort(motion_mag)[-15:]

    overlay = canvas.copy()
    for idx in active_idx:
        trail = traj_array[idx]
        for f in range(1, len(trail)):
            ratio = f / len(trail)
            r = int(255 * ratio)
            b = int(255 * (1 - ratio))
            pt1 = tuple(trail[f - 1].astype(int))
            pt2 = tuple(trail[f].astype(int))
            cv2.line(overlay, pt1, pt2, (b, 0, r), 2, cv2.LINE_AA)
        cv2.circle(overlay, tuple(trail[0].astype(int)), 4, (255, 0, 0), -1)
        cv2.circle(overlay, tuple(trail[-1].astype(int)), 4, (0, 0, 255), -1)

    canvas = cv2.addWeighted(canvas, 0.5, overlay, 0.5, 0)

    cv2.putText(canvas, "Point trajectories (blue=start, red=end)", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    overall_traj = traj_array[active_idx]
    avg_start = overall_traj[:, 0].mean(axis=0)
    avg_end = overall_traj[:, -1].mean(axis=0)
    overall_dir = avg_end - avg_start
    overall_len = np.linalg.norm(overall_dir)
    if overall_len > 10:
        arrow_start = tuple(avg_start.astype(int))
        arrow_end = tuple((avg_start + overall_dir * 1.5).astype(int))
        cv2.arrowedLine(canvas, arrow_start, arrow_end, (0, 255, 255), 4, tipLength=0.15)

    return canvas
