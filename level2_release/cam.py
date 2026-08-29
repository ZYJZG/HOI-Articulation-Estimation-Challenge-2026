"""Camera rotation estimation between views (from level2_2b.cam).

RANSAC over ORB matches on the static background: moving objects (door,
drawer) are rejected as outliers, so the estimated rotation is the dominant
camera rotation even while the articulated part moves.
"""
import numpy as np
import cv2

from config import (
    POSES_ORB_N, POSES_MATCH_RATIO, POSES_RANSAC_THRESH, POSES_MIN_INLIER_FRAC,
)


def _procrustes_rotation(A, B):
    # A, B are (3, m) unit direction columns; find R minimizing |B - R A|
    M = B @ A.T
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def estimate_rotation_ransac(g1, g2, orb, bf, K, ratio=0.8, ang_thresh_deg=2.2,
                             iters=250, min_pts=16, mask1=None, mask2=None,
                             min_feat=6):
    """Dominant camera rotation R between two views (x2 ~ K R K^-1 x1 for static
    background). Moving objects are rejected as outliers, so a large rotating door
    or sliding drawer does not bias the estimate.

    mask1/mask2: optional uint8 masks (same size as g1/g2) marking regions to
    EXCLUDE (hand, moving object). Matches whose keypoint falls in either mask
    are dropped before RANSAC. If too few matches remain, the estimate falls
    back to the unmasked matches."""
    Kinv = np.linalg.inv(K.astype(np.float64))
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
        return None, 0.0, 0
    m = bf.knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < ratio * y.distance]
    if len(good) < min_pts:
        return None, 0.0, len(good)
    if mask1 is not None or mask2 is not None:
        if mask1 is not None:
            mask1 = np.asarray(mask1)
        if mask2 is not None:
            mask2 = np.asarray(mask2)
        def _outside(x, mask, kps):
            return mask is None or mask[int(kps[x].pt[1]), int(kps[x].pt[0])] == 0
        masked = [x for x in good
                  if _outside(x.queryIdx, mask1, k1) and _outside(x.trainIdx, mask2, k2)]
        if len(masked) >= min_feat:
            good = masked
    if len(good) < min_pts:
        return None, 0.0, len(good)
    P = np.float32([k1[x.queryIdx].pt for x in good])
    Q = np.float32([k2[x.trainIdx].pt for x in good])
    v1 = Kinv @ np.hstack([P, np.ones((len(P), 1))]).T
    v2 = Kinv @ np.hstack([Q, np.ones((len(Q), 1))]).T
    v1 /= np.linalg.norm(v1, axis=0, keepdims=True)
    v2 /= np.linalg.norm(v2, axis=0, keepdims=True)
    n = len(good)
    th = np.cos(np.radians(ang_thresh_deg))
    rng = np.random.default_rng(0)
    best_R, best_inl = None, 0
    for _ in range(iters):
        s = rng.choice(n, 3, replace=False)
        R_i = _procrustes_rotation(v1[:, s], v2[:, s])
        dot = np.abs(np.sum(v2 * (R_i @ v1), axis=0))
        inl = int(np.sum(dot > th))
        if inl > best_inl:
            best_inl = inl
            best_R = R_i
    if best_R is None or best_inl < 6:
        return None, 0.0, len(good)
    dot = np.abs(np.sum(v2 * (best_R @ v1), axis=0))
    inl_idx = np.where(dot > th)[0]
    R = _procrustes_rotation(v1[:, inl_idx], v2[:, inl_idx])
    return R, inl_idx.size / n, len(good)


def estimate_rotation(g1, g2, K, orb=None, bf=None):
    """Relative camera rotation R (x2 = R x1 for static 3D points) between two views.
    Returns (R, inlier_fraction, n_matches) or (None, 0, 0)."""
    if orb is None:
        orb = cv2.ORB_create(POSES_ORB_N)
    if bf is None:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
        return None, 0.0, 0
    m = bf.knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < POSES_MATCH_RATIO * y.distance]
    if len(good) < 16:
        return None, 0.0, len(good)
    src = np.float32([k1[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    E, mask = cv2.findEssentialMat(src, dst, K, cv2.RANSAC, 0.999, POSES_RANSAC_THRESH)
    if E is None or mask is None:
        return None, 0.0, len(good)
    n_inl = int(mask.sum())
    if n_inl < max(8, POSES_MIN_INLIER_FRAC * len(good)):
        return None, 0.0, len(good)
    ok, R, t, _ = cv2.recoverPose(E, src, dst, K, mask=mask)
    if not ok:
        return None, 0.0, len(good)
    return R, n_inl / len(good), len(good)


class CameraPose:
    """Compensates camera motion between the frame-0 reference view and the
    interaction window, plus per-frame rotation within the interaction."""

    def __init__(self, seq):
        self.seq = seq
        self.K = seq.K
        self.orb = cv2.ORB_create(POSES_ORB_N)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._cache = {}

    def _gray(self, i):
        if i not in self._cache:
            self._cache[i] = cv2.imread(self.seq.frames[i], cv2.IMREAD_GRAYSCALE)
        return self._cache[i]

    def rotation_frame0_to(self, idx):
        """R such that x_ref ~ R x_0 for static points (frame0 -> frame idx).
        Returns (R, inlier_frac, n_matches)."""
        g0 = self._gray(0)
        gk = self._gray(int(idx))
        return estimate_rotation(g0, gk, self.K, self.orb, self.bf)

    def rotations_within(self, idxs):
        """Consecutive rotations R_k (frame idx_k -> idx_{k+1}) within the
        interaction window; returns list parallel to pairs."""
        Rs = []
        for a, b in zip(idxs[:-1], idxs[1:]):
            R, inl, n = estimate_rotation(self._gray(int(a)), self._gray(int(b)),
                                          self.K, self.orb, self.bf)
            Rs.append(R)
        return Rs

    def to_frame0(self, d_interaction, R_f0_ref, reliable):
        """Rotate a measured axis from interaction-camera coords to frame-0 coords."""
        if not reliable or R_f0_ref is None:
            return d_interaction  # static-camera fallback
        return R_f0_ref.T @ d_interaction
