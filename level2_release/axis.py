"""Baseline axis fitting (from level2_2b.axis).

- ``fit_prismatic``: PCA plane-fit of KLT rays -> sliding direction.
- ``fit_revolute_homography``: revolute axis from homography decomposition
  (diagnostic only in the final pipeline).
"""
import numpy as np
import cv2

from config import KLT_MIN_LIFETIME, DEG2RAD


def rays_from_trajs(trajs, K, scale=1.0, Rs=None):
    """Convert pixel trajectories (scaled coords) to unit ray directions in the
    reference camera frame. If Rs (per-frame rotations rel. to reference) given,
    each frame's ray is corrected: v_k = R_k^T K^-1 x_k. Returns list of (T,3)."""
    Ks = K.copy().astype(np.float64)
    Ks[:2] *= scale
    Kinv = np.linalg.inv(Ks)
    out = []
    for t in trajs:
        T = len(t)
        rays = np.full((T, 3), np.nan)
        valid = ~np.isnan(t[:, 0])
        if valid.sum() < 5:
            out.append(rays)
            continue
        p = np.hstack([t, np.ones((T, 1))])
        v = Kinv @ p.T  # (3, T)
        if Rs is not None:
            # correct each column by R_k^T
            for k in range(T):
                if valid[k]:
                    v[:, k] = Rs[k].T @ v[:, k]
        v = v / np.linalg.norm(v, axis=0, keepdims=True)
        rays[valid] = v[:, valid].T
        out.append(rays)
    return out


def _cov_eigvals(X):
    Xc = X - X.mean(axis=0)
    return np.linalg.eig(np.cov(Xc.T))


def fit_prismatic(rays, min_trajs=3):
    """For each trajectory the rays sweep a plane through the camera centre; all
    those planes contain the sliding direction d. Returns (d, confidence)."""
    normals = []
    for r in rays:
        ok = ~np.isnan(r[:, 0])
        if ok.sum() < 6:
            continue
        X = r[ok]
        w, V = _cov_eigvals(X)
        n = V[:, np.argmin(w)]
        normals.append(n / np.linalg.norm(n))
    if len(normals) < min_trajs:
        return None, 0.0
    N = np.stack(normals)
    # d is the direction most orthogonal to every plane normal
    w, V = _cov_eigvals(N)
    d = V[:, np.argmin(w)]
    d = d / np.linalg.norm(d)
    spread = np.mean(np.abs(N @ d))
    conf = float(np.clip(1.0 - spread, 0.0, 1.0))
    return d, conf


def rotation_axis(R):
    """Unit axis of rotation matrix R (sign-agnostic)."""
    evals, evecs = np.linalg.eig(R)
    i = np.argmin(np.abs(evals - 1.0))
    a = evecs[:, i].real
    a = a / np.linalg.norm(a)
    return a


def homography_rotation_axes(H, K, n_candidates=None, max_angle=120.0):
    """Rotation axes from decomposeHomographyMat. Returns list of unit axes."""
    axes = []
    ret, Rs, ts, Ns = cv2.decomposeHomographyMat(H, K)
    for R in Rs:
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        if ang < 1.0 or ang > max_angle:
            continue
        axes.append(rotation_axis(R))
    return axes


def fit_revolute_homography(warped_frames, mask, K, k1=None, k2=None,
                            min_matches=12, prior=None):
    """Revolute axis from the homography between two warped (camera-compensated)
    frames restricted to the moving-part mask.

    warped_frames: (T,h,w) uint8 camera-compensated frames (flow.py track_points)
    Returns (axis_unit, angle_deg, n_matches, residual)."""
    T, h, w = warped_frames.shape
    if k1 is None or k2 is None:
        # pick the pair with the most motion inside the mask
        k1, k2 = _max_displacement_pair(warped_frames, mask)
    m = mask.astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    orb = cv2.ORB_create(6000)
    kp1, d1 = orb.detectAndCompute(warped_frames[k1], m)
    kp2, d2 = orb.detectAndCompute(warped_frames[k2], m)
    if d1 is None or d2 is None or len(kp1) < min_matches or len(kp2) < min_matches:
        return None, 0.0, 0, 1.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    mm = bf.knnMatch(d1, d2, k=2)
    good = [x for x, y in mm if x.distance < 0.75 * y.distance]
    if len(good) < min_matches:
        return None, 0.0, len(good), 1.0
    src = np.float32([kp1[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, 0.0, len(good), 1.0
    n_inl = int(inl.sum())
    if n_inl < min_matches * 0.5:
        return None, 0.0, len(good), 1.0
    axes = homography_rotation_axes(H, K)
    if not axes:
        return None, 0.0, n_inl, 1.0
    # choose solution closest to prior (usually vertical)
    if prior is not None:
        scores = [abs(np.dot(a, prior)) for a in axes]
        a = axes[int(np.argmax(scores))]
    else:
        a = axes[0]
    # residual: how well do all matches fit under the chosen decomposition
    res = _homography_residual(H, src, dst, inl)
    return a, 0.0, n_inl, float(res)


def _max_displacement_pair(warped_frames, mask):
    T, h, w = warped_frames.shape
    g = [cv2.GaussianBlur(f, (0, 0), 1.0) for f in warped_frames]
    best, bk1, bk2 = 0.0, 0, min(T - 1, 1)
    # sparse sampling for speed: try pairs spanning the window
    span = max(1, T // 4)
    for k1 in range(0, T - span, max(1, T // 10)):
        k2 = min(T - 1, k1 + span)
        f = cv2.calcOpticalFlowFarneback(g[k1], g[k2], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(f, axis=2)[mask > 0]
        if len(mag) == 0:
            continue
        score = np.median(mag)
        if score > best:
            best, bk1, bk2 = score, k1, k2
    return bk1, bk2


def _homography_residual(H, src, dst, inl):
    if inl is None:
        return 1.0
    p = cv2.perspectiveTransform(src, H)
    err = np.linalg.norm(p - dst, axis=2)[inl[:, 0] > 0]
    if len(err) == 0:
        return 1.0
    return float(np.median(err))


def classify_motion(rays, trajs):
    """Return 'revolute' / 'prismatic' / None and a score based on trajectory
    curvature vs linearity (used for confidence, not for the submission type)."""
    planes, cones = [], []
    for r in rays:
        ok = ~np.isnan(r[:, 0])
        if ok.sum() < 8:
            continue
        X = r[ok]
        w, V = _cov_eigvals(X)
        n = V[:, np.argmin(w)]
        planes.append(np.linalg.norm(X @ n))
        # cone: residual after removing the mean projection on candidate axis
        d = V[:, np.argmax(w)]  # direction of max spread
        d = d / np.linalg.norm(d)
        cones.append(np.std(X @ d))
    if not planes:
        return None, 0.0
    plane_res = np.mean(planes)
    cone_res = np.mean(cones)
    score = np.clip(cone_res - plane_res, 0, 1)
    return ("revolute" if score > 0.02 else "prismatic"), float(score)
