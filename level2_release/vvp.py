"""Vertical vanishing point (world-up direction) estimation (from level2_2b.vvp).

Used to get the world-up direction in frame-0 camera coordinates, which is the
axis for revolute (door) clips.
"""
import numpy as np
import cv2


def vertical_lines_vvp(gray, K):
    """Estimate the world-up direction (vertical vanishing point) from a frame.

    Returns unit direction u (camera coords) or None. Uses LSD line segments,
    keeps near-vertical segments, and solves the least-squares vanishing point.
    """
    h, w = gray.shape
    lsd = cv2.createLineSegmentDetector()
    try:
        lines = lsd.detect(gray)[0]
    except Exception:
        lines = None
    if lines is None or len(lines) < 8:
        # fallback: Hough on Canny
        edges = cv2.Canny(gray, 80, 200)
        segs = cv2.HoughLinesP(edges, 1, np.pi / 360, 120, minLineLength=60, maxLineGap=12)
        if segs is None or len(segs) < 8:
            return None
        lines = segs[:, 0].astype(np.float64).reshape(-1, 4)
    else:
        lines = lines.reshape(-1, 4)
    segs = []
    for x1, y1, x2, y2 in lines:
        dx, dy = x2 - x1, y2 - y1
        L = np.hypot(dx, dy)
        if L < 40:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        # image y is down; a vertical 3D line has slope near +-90 in image
        ang = ((ang + 90) % 180) - 90
        if abs(ang) > 40:  # within 40 deg of vertical in the image
            segs.append((x1, y1, x2, y2))
    if len(segs) < 8:
        return None
    norms, offs = [], []
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        n = np.array([-dy, dx], float)
        n /= np.linalg.norm(n)
        norms.append(n)
        offs.append(n @ np.array([x1, y1]))
    norms = np.array(norms)
    offs = np.array(offs)
    N = len(segs)
    rng = np.random.default_rng(1)
    best_p, best_cnt = None, 0
    tol = max(18.0, 0.03 * w)
    for _ in range(300):
        i, j = rng.choice(N, 2, replace=False)
        M = np.stack([norms[i], norms[j]])
        o = np.array([offs[i], offs[j]])
        if abs(np.linalg.det(M)) < 1e-6:
            continue
        p = np.linalg.solve(M, o)
        # vanishing point must be reasonably off the image centre (lines that
        # actually converge)
        if np.hypot(p[0] - w / 2, p[1] - h / 2) < 0.12 * min(w, h):
            continue
        dist = np.abs(norms @ p - offs)
        cnt = int(np.sum(dist < tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_p = p
    if best_p is None or best_cnt < 6:
        return None
    # refine on inliers
    dist = np.abs(norms @ best_p - offs)
    inl = dist < tol
    A = norms[inl]
    b = offs[inl]
    p, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = p
    Kinv = np.linalg.inv(K.astype(np.float64))
    v = Kinv @ np.array([cx, cy, 1.0])
    v = v / np.linalg.norm(v)
    # The vanishing point gives world-up up to sign; the two candidates are
    # antipodal. Return the one pointing upward in the image (y<0, since camera y
    # is down) so the caller gets a consistent "up".
    if v[1] > 0:
        v = -v
    return v
