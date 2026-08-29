"""Frame-0 camera geometry helpers extracted from level2_2b.build_predictions.

Only the two methods that the level2_2c pipeline actually calls are kept:

- ``estimate_r0_early``: chain-independent SIFT + essential-matrix estimate of
  the rotation from frame 0 to an early interaction frame.
- ``world_up_frame0``: world-up in frame-0 coordinates from vertical vanishing
  points (VVP) at frame 0 and at the early interaction frame, blended with the
  ``tilt_factor`` against the ideal vertical.

The per-clip "Solver.solve" measurement loop of level2_2b is intentionally not
replicated here; the release pipeline measures the prismatic axis in
``build_predictions.py`` (base PCA/RANSAC + SfM-corrected fits).
"""
import numpy as np
import cv2

from config import FLOW_SCALE
from vvp import vertical_lines_vvp


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else None


class Solver:
    """Frame-0 geometry solver (world-up + frame0->early rotation)."""

    def __init__(self, tilt_factor=1.0):
        self.sift = cv2.SIFT_create(5000)
        self.bf_sift = cv2.BFMatcher(cv2.NORM_L2)
        self.diag = {}
        self.tilt_factor = tilt_factor
        self._vpv_disagree = 0.0
        self._vpv_fallback = False

    # ------------------------------------------------------------------ #
    # door world-up (unchanged from level2_2a/2b, validated on leaderboard)
    # ------------------------------------------------------------------ #
    def world_up_frame0(self, s, fa, best=None):
        g0 = cv2.imread(s.frames[0], cv2.IMREAD_GRAYSCALE)
        est = []
        u0 = vertical_lines_vvp(g0, s.K)
        if u0 is not None:
            ang = np.degrees(np.arccos(np.clip(abs(u0 @ np.array([0., -1., 0.])), -1, 1)))
            if ang < 35:
                est.append(u0)
        if best is None:
            best = self.estimate_r0_early(s, fa)
        if best is not None:
            _, R0e, inl0, n0, j0 = best
            g_early = cv2.imread(s.frames[int(fa.idx[j0])], cv2.IMREAD_GRAYSCALE)
            ue = vertical_lines_vvp(g_early, s.K)
            if ue is not None:
                ang = np.degrees(np.arccos(np.clip(abs(ue @ np.array([0., -1., 0.])), -1, 1)))
                if ang < 35 and inl0 > 0.3:
                    est.append(normalize(R0e.T @ ue))
        if not est:
            u = np.array([0.0, -1.0, 0.0])
        else:
            ref = est[0]
            avg = np.zeros(3)
            for v in est:
                if v @ ref < 0:
                    v = -v
                avg += v
            u = normalize(avg)
        self._vpv_fallback = len(est) == 0
        vert = np.array([0.0, -1.0, 0.0])
        u = normalize(self.tilt_factor * u + (1.0 - self.tilt_factor) * vert)
        disagree = 0.0
        if len(est) >= 2:
            a, b = est[0], est[1]
            if b @ a < 0:
                b = -b
            disagree = float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
        self._vpv_disagree = disagree
        return u, best

    def estimate_r0_early(self, s, fa):
        Ks = fa.Ks
        g0 = cv2.imread(s.frames[0], 0)
        g0 = cv2.resize(g0, None, fx=FLOW_SCALE, fy=FLOW_SCALE)
        best = None
        for j in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
            if j >= len(fa.idx):
                break
            gk = fa.gray[j]
            k1, d1 = self.sift.detectAndCompute(g0, None)
            k2, d2 = self.sift.detectAndCompute(gk, None)
            if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
                continue
            m = self.bf_sift.knnMatch(d1, d2, k=2)
            good = [x for x, y in m if x.distance < 0.8 * y.distance]
            if len(good) < 12:
                continue
            src = np.float32([k1[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
            dst = np.float32([k2[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
            E, mask = cv2.findEssentialMat(src, dst, Ks, cv2.RANSAC, 0.999, 2.0)
            if E is None or mask is None:
                continue
            n_inl = int(mask.sum())
            if n_inl < 12:
                continue
            ok, R, t, _ = cv2.recoverPose(E, src, dst, Ks, mask=mask)
            if not ok:
                continue
            inl_frac = n_inl / len(good)
            score = inl_frac * min(len(good), 150)
            if best is None or score > best[0]:
                best = (score, R, inl_frac, len(good), j)
        return best
