import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List

from raft_flow import compute_flow_raft


def flow_to_hsv(flow: np.ndarray) -> np.ndarray:
    u, v = flow[..., 0], flow[..., 1]
    mag, ang = cv2.cartToPolar(u, v)

    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)

    mag_max = np.percentile(mag, 95)
    if mag_max < 1:
        mag_max = 1
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / mag_max * 255, 0, 255).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def compute_raft_flow_viz(
    frame1: np.ndarray, frame2: np.ndarray
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]], Optional[np.ndarray]]:
    flow, mag, ang = compute_flow_raft(frame1, frame2)

    if flow is None:
        return None, None, None

    hsv_viz = flow_to_hsv(flow)

    stats = compute_flow_statistics(flow[..., 0], flow[..., 1], mag, ang)
    return hsv_viz, stats, flow


def compute_flow_statistics(
    u: np.ndarray, v: np.ndarray,
    mag: np.ndarray, ang: np.ndarray,
) -> Dict[str, float]:
    region_mask = (mag > 1.0).astype(np.uint8) * 255
    kernel = np.ones((7, 7), np.uint8)
    region_mask = cv2.morphologyEx(region_mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(region_mask > 0)
    if len(ys) < 30:
        return {}

    u_r = u[ys, xs]
    v_r = v[ys, xs]
    mag_r = mag[ys, xs]
    ang_r = ang[ys, xs]

    mean_mag = float(np.mean(mag_r))
    if mean_mag < 0.5:
        return {}

    hist = cv2.calcHist([ang_r.astype(np.float32)], [0], None,
                        [36], [-np.pi, np.pi]).flatten()
    hist = hist / (hist.sum() + 1e-10)
    entropy = -np.sum(hist * np.log(hist + 1e-10))

    curl = cv2.Sobel(v, cv2.CV_64F, 1, 0, ksize=3) - cv2.Sobel(u, cv2.CV_64F, 0, 1, ksize=3)
    div = cv2.Sobel(u, cv2.CV_64F, 1, 0, ksize=3) + cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=3)
    curl_r = curl[ys, xs]
    div_r = div[ys, xs]

    mean_curl = float(np.mean(np.abs(curl_r)))
    mean_div = float(np.mean(np.abs(div_r)))
    mag_cv = float(np.std(mag_r) / (mean_mag + 1e-10))
    ang_circular_std = float(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * ang_r))) + 1e-10)))
    curl_div_ratio = mean_curl / (mean_div + 1e-6)

    return {
        "entropy": entropy,
        "ang_circular_std": ang_circular_std,
        "mag_cv": mag_cv,
        "curl_div_ratio": curl_div_ratio,
        "mean_mag": mean_mag,
        "n_pixels": len(ys),
    }


def aggregate_flow_statistics(stats_list: List[Dict[str, float]]) -> Dict[str, float]:
    valid = [s for s in stats_list if s]
    if not valid:
        return {}

    result = {}
    keys = ["entropy", "ang_circular_std", "mag_cv", "curl_div_ratio", "mean_mag"]
    for k in keys:
        vals = [s[k] for s in valid]
        result[k] = float(np.mean(vals))
    result["n_pairs"] = len(valid)
    return result


def draw_dense_flow_arrows(
    frame1: np.ndarray,
    flow: np.ndarray,
    step: int = 20,
    threshold_pct: int = 70,
    max_arrows: int = 80,
) -> np.ndarray:
    canvas = frame1.copy()
    h, w = canvas.shape[:2]
    u, v = flow[..., 0], flow[..., 1]
    mag = np.sqrt(u ** 2 + v ** 2)

    mag_threshold = np.percentile(mag, threshold_pct)
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]

    arrows_drawn = 0
    for y, x in zip(ys.ravel(), xs.ravel()):
        if arrows_drawn >= max_arrows:
            break
        if 0 <= y < h and 0 <= x < w and mag[y, x] > mag_threshold:
            dx, dy = u[y, x], v[y, x]
            mag_local = np.sqrt(dx ** 2 + dy ** 2)
            if mag_local < 2:
                continue
            scale = 1.0
            ex = int(x + dx * scale)
            ey = int(y + dy * scale)
            angle = np.arctan2(dy, dx)
            hue = int((angle + np.pi) / (2 * np.pi) * 180)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
            color = tuple(int(c) for c in color)
            cv2.arrowedLine(canvas, (x, y), (ex, ey), color, 2, tipLength=0.25)
            arrows_drawn += 1

    cv2.putText(canvas, f"Flow arrows (color=direction, {arrows_drawn} pts)", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return canvas
