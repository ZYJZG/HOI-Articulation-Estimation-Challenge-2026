import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict

from model_utils import ensure_hand_landmarker_task

_HAND_LANDMARKER = None
_PROJECT_MODELS_DIR = Path(__file__).resolve().parent / "models"


def _get_hand_landmarker():
    global _HAND_LANDMARKER
    if _HAND_LANDMARKER is not None:
        return _HAND_LANDMARKER
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        model_path = ensure_hand_landmarker_task(_PROJECT_MODELS_DIR)
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            num_hands=2,
            min_hand_detection_confidence=0.5,
        )
        _HAND_LANDMARKER = vision.HandLandmarker.create_from_options(options)
        return _HAND_LANDMARKER
    except Exception as e:
        print(f"  [WARN] Failed to load hand landmarker: {e}")
        _HAND_LANDMARKER = None
        return None


def detect_hand_landmarks(image: np.ndarray) -> Optional[List]:
    landmarker = _get_hand_landmarker()
    if landmarker is None:
        return None
    from mediapipe import Image as MpImage
    from mediapipe import ImageFormat
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks or len(result.hand_landmarks) == 0:
        return None
    return result.hand_landmarks


def hand_landmarks_to_array(hand_landmarks, w: int, h: int) -> np.ndarray:
    pts = np.zeros((len(hand_landmarks), 2), dtype=np.float32)
    for i, lm in enumerate(hand_landmarks):
        pts[i, 0] = lm.x * w
        pts[i, 1] = lm.y * h
    return pts


def draw_hand_overlay(image: np.ndarray, landmarks_list: List) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]

    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    for hand_idx, landmarks in enumerate(landmarks_list):
        color = (0, 255, 0) if hand_idx == 0 else (0, 255, 255)
        pts = hand_landmarks_to_array(landmarks, w, h)

        for i, j in CONNECTIONS:
            if i < len(pts) and j < len(pts):
                pt1 = tuple(pts[i].astype(int))
                pt2 = tuple(pts[j].astype(int))
                cv2.line(canvas, pt1, pt2, color, 2, cv2.LINE_AA)

        for i, pt in enumerate(pts):
            cx, cy = int(pt[0]), int(pt[1])
            radius = 5 if i == 0 else 3
            cv2.circle(canvas, (cx, cy), radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius, color, 1, cv2.LINE_AA)

        if len(pts) > 0:
            cx, cy = int(pts[0, 0]), int(pts[0, 1])
            cv2.circle(canvas, (cx, cy), 8, (0, 0, 255), 2, cv2.LINE_AA)

    return canvas


def get_hand_crop(image: np.ndarray, landmarks_list: List,
                  margin: int = 60, output_size: int = 256) -> Optional[np.ndarray]:
    if not landmarks_list:
        return None

    h, w = image.shape[:2]
    pts = hand_landmarks_to_array(landmarks_list[0], w, h)

    x_min, y_min = pts.min(axis=0).astype(int)
    x_max, y_max = pts.max(axis=0).astype(int)

    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(w, x_max + margin)
    y_max = min(h, y_max + margin)

    if x_max <= x_min or y_max <= y_min:
        return None

    crop = image[y_min:y_max, x_min:x_max]
    crop = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return crop


def get_hand_features(image: np.ndarray) -> Dict:
    h, w = image.shape[:2]
    lms = detect_hand_landmarks(image)
    if lms is None:
        return {}

    pts = hand_landmarks_to_array(lms[0], w, h)
    wrist = pts[0]
    idx_mcp = pts[5]
    pinky_mcp = pts[17]
    mid_mcp = pts[9]

    palm_dir = np.arctan2(mid_mcp[1] - wrist[1], mid_mcp[0] - wrist[0])

    v1 = idx_mcp - wrist
    v2 = pinky_mcp - wrist
    normal = np.cross(np.append(v1, 0), np.append(v2, 0))
    tilt = np.arctan2(normal[2], np.linalg.norm(normal[:2]))

    tip_indices = [4, 8, 12, 16, 20]
    openness = float(np.mean([np.linalg.norm(pts[ti] - wrist) for ti in tip_indices]))

    return {
        "wrist": wrist,
        "palm_dir": palm_dir,
        "tilt": tilt,
        "openness": openness,
    }


def compute_hand_flow_statistics(
    frame_paths: List[str],
) -> Dict[str, float]:
    hand_data = []
    for fp in frame_paths:
        img = cv2.imread(fp)
        if img is None:
            continue
        feats = get_hand_features(img)
        if feats:
            hand_data.append(feats)

    if len(hand_data) < 2:
        return {}

    wrists = np.array([hd["wrist"] for hd in hand_data])
    palm_dirs = np.array([hd["palm_dir"] for hd in hand_data])

    total_orient_change = float(abs((palm_dirs[-1] - palm_dirs[0] + np.pi) % (2 * np.pi) - np.pi))

    wrist_disp = wrists[1:] - wrists[:-1]
    wrist_dir_var = float(np.var(np.arctan2(wrist_disp[:, 1], wrist_disp[:, 0]))) if len(wrist_disp) > 1 else 0.0
    wrist_speed_std = float(np.std(np.linalg.norm(wrist_disp, axis=1)))

    if len(wrists) >= 4:
        t = np.arange(len(wrists)).reshape(-1, 1).astype(np.float64)
        A = np.hstack([t, np.ones_like(t)])
        coeff, _, _, _ = np.linalg.lstsq(A, wrists.astype(np.float64), rcond=None)
        fitted = A @ coeff
        residuals = np.mean((wrists - fitted) ** 2)
        wrist_linearity = float(np.sqrt(residuals))
    else:
        wrist_linearity = 0.0

    return {
        "orient_change": total_orient_change,
        "wrist_dir_var": wrist_dir_var,
        "wrist_speed_std": wrist_speed_std,
        "wrist_linearity": wrist_linearity,
        "n_hand_frames": len(hand_data),
    }


def compute_wrist_trajectory_image(frame_paths: List[str],
                                    canvas_size: Tuple[int, int] = (1408, 256)) -> Optional[np.ndarray]:
    wrist_positions = []
    for fp in frame_paths:
        img = cv2.imread(fp)
        if img is None:
            continue
        feats = get_hand_features(img)
        if feats:
            wrist_positions.append(feats["wrist"])

    if len(wrist_positions) < 2:
        return None

    wrist_positions = np.array(wrist_positions)
    ws = wrist_positions[:, 0]
    hs = wrist_positions[:, 1]

    canvas = np.zeros((*canvas_size, 3), dtype=np.uint8)

    margin = 30
    draw_w = canvas_size[1] - 2 * margin
    draw_h = canvas_size[0] - 2 * margin

    if ws.max() - ws.min() > 1:
        xs = margin + (ws - ws.min()) / (ws.max() - ws.min() + 1e-10) * draw_w
    else:
        xs = np.full_like(ws, canvas_size[1] // 2)

    if hs.max() - hs.min() > 1:
        ys = margin + (hs - hs.min()) / (hs.max() - hs.min() + 1e-10) * draw_h
    else:
        ys = np.full_like(hs, canvas_size[0] // 2)

    for i in range(1, len(xs)):
        ratio = i / len(xs)
        r = int(255 * ratio)
        b = int(255 * (1 - ratio))
        pt1 = (int(xs[i - 1]), int(ys[i - 1]))
        pt2 = (int(xs[i]), int(ys[i]))
        cv2.line(canvas, pt1, pt2, (b, 0, r), 3, cv2.LINE_AA)

    for i in range(len(xs)):
        color = (255, 0, 0) if i == 0 else (0, 0, 255) if i == len(xs) - 1 else (128, 128, 128)
        cv2.circle(canvas, (int(xs[i]), int(ys[i])), 5, color, -1, cv2.LINE_AA)

    cv2.putText(canvas, "WRIST trajectory (blue=start, red=end)", (margin, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    return canvas
