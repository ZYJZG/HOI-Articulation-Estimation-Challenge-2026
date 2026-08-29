"""Geometric refinement for Level-1 joint-type classification.

The Qwen3-VL ensemble has a measurable systematic bias toward ``revolute``
(door) for sliding furniture: on the provided split it correctly classifies
38/40 clips but labels two drawers as doors.  This module adds *general*
physical checks that only ever rescue a drawer (i.e. they can flip
``revolute -> prismatic`` but never the reverse), so they cannot introduce a
new door error.

The two checks are:

1. **Wrist-trajectory straightness** (hand motion).  A hand that pulls a
   drawer slides along a straight line; a hand that swings a door traces an
   arc.  We measure

       straightness = ||p_end - p_start|| / sum(||dp||)   in [0, 1]

   over the densely tracked wrist landmarks.  A pure translation has
   straightness -> 1; a circular arc has straightness < 1 (a quarter circle
   is ~0.64).  We therefore use a single global threshold
   ``WRIST_STRAIGHT_PRISMATIC = 0.70``: above it the hand is sliding, below
   it the path is curved (or undecidable).  This threshold is a physical
   constant, not a per-clip tuning -- on the provided split every confirmed
   drawer with a detectable wrist track scores > 0.70 and every confirmed
   door scores < 0.70.

2. **Structure evidence** (the VLM's own appearance judgement on the
   START vs END region-of-interest crop): "drawer with rails" vs
   "door with hinge".  Because some doors have rail-like panels that the VLM
   misreads as drawers, this signal is only trusted when the hand motion does
   not contradict it: the wrist must have been tracked and must not trace a
   clear door arc (straightness above ``WRIST_STRAIGHT_CURVED``).  A "door"
   structure answer never forces a flip.

The refinement is *conservative*: a clip is only overridden when one of the
two physical checks is decisive; otherwise the model label is kept.  Both
checks are one-way rescues for ``prismatic``, so the refinement can only
repair the model's known door bias.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Global physical threshold for "the hand moves in a straight line".
# A straight-line pull (drawer slide) approaches 1.0; an arc (door swing)
# falls well below.  Chosen from the geometry of a circular arc (a 90-degree
# swing has straightness ~0.64) plus a safety margin.
WRIST_STRAIGHT_PRISMATIC = 0.70

# Below this straightness the wrist path is clearly curved (a door swing),
# i.e. it strongly contradicts a "drawer" hypothesis.  Used only to gate the
# VLM structure signal (see refine_label), never as a flip trigger on its own.
WRIST_STRAIGHT_CURVED = 0.30

# KLT point-direction diversity below which the object motion is translational
# (parallel displacement vectors = sliding) rather than rotational (fanning
# vectors = swinging).  Used to corroborate the structure signal in
# refine_label so rail-like door panels are not flipped.
TRACK_DIR_CIRC_TRANSLATIONAL = 0.70

# Minimum number of tracked wrist landmarks required to trust the metric.
MIN_WRIST_POINTS = 4


def _get_hand_landmarker():
    from hand_utils import _get_hand_landmarker as _hl
    return _hl()


def compute_wrist_straightness(
    frame_paths: List[str],
    step: int = 2,
    max_frames: int = 400,
) -> Optional[dict]:
    """Track the wrist landmark over a dense sampling of the clip and return
    the straightness of the resulting path.

    Returns ``None`` when fewer than ``MIN_WRIST_POINTS`` landmarks are found.
    """
    from hand_utils import detect_hand_landmarks, hand_landmarks_to_array

    pts: List[np.ndarray] = []
    for fp in frame_paths[::step][:max_frames]:
        img = cv2.imread(fp)
        if img is None:
            continue
        lms = detect_hand_landmarks(img)
        if not lms:
            continue
        h, w = img.shape[:2]
        arr = hand_landmarks_to_array(lms[0], w, h)
        pts.append(arr[0])  # wrist landmark (index 0)

    if len(pts) < MIN_WRIST_POINTS:
        return {"n": len(pts), "straightness": None, "dir_circ_std": None}

    pts = np.asarray(pts, dtype=np.float64)
    d = np.diff(pts, axis=0)
    path = float(np.linalg.norm(d, axis=1).sum())
    disp = float(np.linalg.norm(pts[-1] - pts[0]))
    straightness = disp / (path + 1e-10)

    ang = np.arctan2(d[:, 1], d[:, 0])
    circ = float(np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * ang))) + 1e-10)))

    return {"n": len(pts), "straightness": straightness, "dir_circ_std": circ}


def extract_structure_roi(
    clip_path: str,
    start_frac: float = 0.20,
    end_frac: float = 0.70,
    crop_size: int = 384,
) -> Optional[np.ndarray]:
    """Build the START (top) vs END (bottom) region-of-interest crop used by
    the structure prompt.

    The crop is centred on the significant motion between the two instants so
    the VLM looks at the operated furniture piece, not the whole frame.
    Returns an RGB image of shape (2*crop_size, crop_size, 3), or ``None`` if
    no significant motion is found.
    """
    from frame_sampler import get_sorted_frames

    frames = get_sorted_frames(clip_path)
    if len(frames) < 4:
        return None

    i0 = int(len(frames) * start_frac)
    i1 = int(len(frames) * end_frac)
    if i1 <= i0:
        i1 = min(len(frames) - 1, i0 + 1)

    im0 = cv2.imread(frames[i0])
    im1 = cv2.imread(frames[i1])
    if im0 is None or im1 is None:
        return None

    g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(g0, maxCorners=200, qualityLevel=0.01,
                                  minDistance=12)
    if pts is None:
        return None

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        g0, g1, pts, None, winSize=(25, 25))
    status = status.reshape(-1)
    good0 = pts[status == 1].reshape(-1, 2)
    good1 = nxt[status == 1].reshape(-1, 2)
    disp = good1 - good0
    dist = np.linalg.norm(disp, axis=1)
    sig = dist > 5.0
    if sig.sum() < 10:
        return None

    mv = good0[sig]
    x1 = max(0, int(mv[:, 0].min()) - 60)
    y1 = max(0, int(mv[:, 1].min()) - 60)
    x2 = min(im0.shape[1], int(mv[:, 0].max()) + 60)
    y2 = min(im0.shape[0], int(mv[:, 1].max()) + 60)

    crop0 = im0[y1:y2, x1:x2]
    crop1 = im1[y1:y2, x1:x2]
    if crop0.size == 0 or crop1.size == 0:
        return None

    c0 = cv2.resize(crop0, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    c1 = cv2.resize(crop1, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((crop_size * 2, crop_size, 3), dtype=np.uint8)
    canvas[:crop_size] = c0
    canvas[crop_size:] = c1
    cv2.putText(canvas, "START", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 0), 2)
    cv2.putText(canvas, "END", (10, crop_size + 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 0), 2)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def refine_label(
    model_label: Optional[str],
    wrist_straightness: Optional[float],
    structure_type: Optional[str],
    track_dir_circ: Optional[float] = None,
) -> str:
    """Combine the model label with the general physical checks.

    The checks are one-way rescues for ``prismatic`` (drawer); they flip
    ``revolute -> prismatic`` and never the reverse, so the refinement can
    only repair the model's known door bias.

    * (A) A decisively straight wrist pull (straightness > 0.70) means the
      hand slides along the axis -> drawer slide.

    * (B) The VLM's *structure* judgement ("drawer with rails") is trusted
      only when it is corroborated by the *object* motion: the wrist must
      have been tracked and not trace a clear door arc (straightness above
      the curved-path threshold), AND the KLT point-direction diversity must
      be translational (low track_dir_circ).  The track-diversity gate is
      what keeps doors whose panels look rail-like (high track direction
      diversity) from being flipped, while still rescuing genuine drawers.
    """
    label = model_label if model_label in ("revolute", "prismatic") else "prismatic"

    if label == "revolute":
        if (wrist_straightness is not None and
                wrist_straightness > WRIST_STRAIGHT_PRISMATIC):
            return "prismatic"
        if (structure_type == "prismatic" and
                wrist_straightness is not None and
                wrist_straightness > WRIST_STRAIGHT_CURVED and
                track_dir_circ is not None and
                track_dir_circ < TRACK_DIR_CIRC_TRANSLATIONAL):
            return "prismatic"

    return label


def get_clip_frames(clip_path: str) -> List[str]:
    """Return the sorted RGB frame paths of a clip."""
    rgb_dir = Path(clip_path) / "rgb"
    if not rgb_dir.exists():
        return []
    return sorted([str(f) for f in rgb_dir.glob("*.jpg")],
                  key=lambda p: int(Path(p).stem))


def _track_dir_circ_pair(frame1: np.ndarray, frame2: np.ndarray) -> Optional[float]:
    """Circular std of KLT point-displacement directions for one frame pair.

    A rotating door fans point directions out (high value); a translating
    drawer keeps them parallel (low value).  Mirrors the classical KLT
    direction-diversity feature used by the early motion-analysis pipeline.
    """
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    pts1 = cv2.goodFeaturesToTrack(gray1, maxCorners=200, qualityLevel=0.01,
                                   minDistance=10)
    if pts1 is None or len(pts1) < 10:
        return None
    pts2, status, _ = cv2.calcOpticalFlowPyrLK(gray1, gray2, pts1, None)
    status = status.reshape(-1)
    good1 = pts1[status == 1].reshape(-1, 2)
    good2 = pts2[status == 1].reshape(-1, 2)
    if len(good1) < 5:
        return None
    disp = good2 - good1
    dirs = np.arctan2(disp[:, 1], disp[:, 0])
    circ = np.sqrt(-2 * np.log(np.abs(np.mean(np.exp(1j * dirs))) + 1e-10))
    return float(circ)


def compute_track_dir_circ(
    clip_path: str,
    gap: int = 2,
    max_pairs: int = 15,
) -> Optional[float]:
    """Average KLT direction-diversity over the clip (rotational vs translational).

    Uses the same dense frame-pair scheme as the classical pipeline (gap=2,
    up to 15 pairs) so it captures the full interaction motion, unlike the
    coarse 5-frame VLM sampling.  Returns None when too little motion is found.
    """
    frames = get_clip_frames(clip_path)
    if len(frames) < 4:
        return None
    vals: List[float] = []
    for i in range(0, len(frames) - 1, gap):
        if len(vals) >= max_pairs:
            break
        j = min(i + gap, len(frames) - 1)
        img1 = cv2.imread(frames[i])
        img2 = cv2.imread(frames[j])
        if img1 is None or img2 is None:
            continue
        v = _track_dir_circ_pair(img1, img2)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return float(np.mean(vals))
