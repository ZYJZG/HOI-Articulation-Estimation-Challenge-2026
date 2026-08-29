"""Optical-flow + point-tracking analysis of the interaction window
(from level2_2b.flow).

Camera motion (egocentric head rotation) is removed ANALYTICALLY: points are
tracked in raw image coordinates, and each frame's dominant rotation R_k
(background-consistent) is used to rotate ray directions into the reference
camera frame. No image warping is used for tracking, avoiding KLT drift.

The per-pair rotation chain can be computed in TWO passes: the first pass
estimates rotations while excluding only the hand; the second pass re-runs
the chain while ALSO excluding the detected moving part (net-displacement
mask). Excluding the moving part removes its (self-consistent) feature
matches from the background-rotation RANSAC, which reduces the accumulated
drift that dominates the drawer-axis azimuth error.
"""
import cv2
import numpy as np

from cam import estimate_rotation_ransac
from config import (
    FLOW_SCALE, FLOW_THRESH, FLOW_MIN_OBJECT_PX,
    KLT_MAX_POINTS, KLT_MIN_DIST, KLT_WIN, KLT_MIN_LIFETIME,
    EXCLUDE_OBJECT_DILATE,
)


def residual_flow(g_prev, g_cur, H):
    """Flow of g_cur relative to g_prev after aligning camera motion (H: g_prev->g_cur).
    Static background has ~zero residual; moving parts have large residual."""
    h, w = g_prev.shape
    if H is not None:
        warped = cv2.warpPerspective(g_prev, H, (w, h))
    else:
        warped = g_prev
    f = cv2.calcOpticalFlowFarneback(
        warped, g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    return f


def dilate_mask(mask, ksize):
    if mask is None or not mask.any():
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(mask.astype(np.uint8), k)


class FlowAnalysis:
    """Optical-flow + point-tracking analysis of the interaction window."""

    def __init__(self, seq, idx, hand_masks=None):
        self.seq = seq
        self.idx = np.asarray(idx)
        self.scale = FLOW_SCALE
        self.T = len(idx)
        self.gray = []
        for i in self.idx:
            img = cv2.imread(seq.frames[i], cv2.IMREAD_GRAYSCALE)
            if self.scale != 1.0:
                img = cv2.resize(img, None, fx=self.scale, fy=self.scale,
                                 interpolation=cv2.INTER_AREA)
            self.gray.append(img)
        self.h, self.w = self.gray[0].shape
        self.hand_masks = hand_masks  # list(T) bool masks at scaled res or None
        self.orb = cv2.ORB_create(8000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.Ks = seq.K.copy().astype(np.float64)
        self.Ks[:2] *= self.scale
        # reference frame = middle of interaction window
        self.r = self.T // 2
        # caches (computed lazily, reused across passes)
        self.Rs = None
        self.H_rot = None
        self._net_mag = None
        self.mask = None
        self._motion_frac = None

    # ------------------------------------------------------------------ #
    # cached building blocks
    # ------------------------------------------------------------------ #
    def compute_camera_rotations(self, exclude_masks=None):
        """R_k: rotation that maps reference-camera rays to frame-k camera rays for
        static points (x_k ~ Ks R_k Ks^-1 x_ref). R_r = I. Also stores rotation-only
        homographies H_rot_k = Ks R_k Ks^-1.

        exclude_masks: optional list(T) uint8 masks marking pixels to exclude from
        the background-rotation estimate (hand / moving object).
        """
        Rs = [np.eye(3)] * self.T
        r = self.r
        # forward from r
        for k in range(r + 1, self.T):
            mk1 = exclude_masks[k - 1] if exclude_masks is not None else None
            mk2 = exclude_masks[k] if exclude_masks is not None else None
            R, inl, n = estimate_rotation_ransac(self.gray[k - 1], self.gray[k],
                                                 self.orb, self.bf, self.Ks,
                                                 mask1=mk1, mask2=mk2)
            if R is None:
                Rs[k] = Rs[k - 1]
            else:
                Rs[k] = R @ Rs[k - 1]
        # backward from r
        for k in range(r - 1, -1, -1):
            mk1 = exclude_masks[k + 1] if exclude_masks is not None else None
            mk2 = exclude_masks[k] if exclude_masks is not None else None
            R, inl, n = estimate_rotation_ransac(self.gray[k + 1], self.gray[k],
                                                 self.orb, self.bf, self.Ks,
                                                 mask1=mk1, mask2=mk2)
            if R is None:
                Rs[k] = Rs[k + 1]
            else:
                Rs[k] = np.linalg.inv(R) @ Rs[k + 1]
        self.Rs = Rs
        self.H_rot = [self.Ks @ R @ np.linalg.inv(self.Ks) for R in Rs]
        return Rs

    def homographies(self):
        """Rotation-only homographies to the reference frame (cached)."""
        if self.H_rot is None:
            self.compute_camera_rotations()
        return self.H_rot

    def net_displacement(self):
        """Accumulated residual displacement in reference coordinates. Background
        oscillates (net ~0); the articulated part accumulates a large net offset.
        Cached; recomputed automatically if Rs changed."""
        if self._net_mag is not None:
            return self._net_mag
        self.homographies()
        h, w = self.h, self.w
        acc = np.zeros((h, w, 2), np.float32)
        for k in range(self.T - 1):
            f = residual_flow(self.gray[k], self.gray[k + 1], self.H_rot[k])
            A = self.Rs[k][:2, :2]  # approx rotation part maps disp into ref coords
            acc += f @ A.T
        net = acc / (self.T - 1)
        self._net_mag = np.linalg.norm(net, axis=2)
        return self._net_mag

    def motion_mask(self, open_ksize=5, min_area_frac=0.004):
        """Moving-object region from NET displacement (in reference-frame coords),
        excluding the hand, keeping the largest coherent component. Cached."""
        if self.mask is not None:
            return self.mask
        self.net_displacement()
        net = self._net_mag
        mu = float(np.median(net))
        sigma = 1.4826 * float(np.median(np.abs(net - mu)))
        t = mu + max(1.8 * sigma, 1.0)
        presence = (net > t).astype(np.uint8) * 255
        hm = self._hand_union()
        if hm is not None and hm.any():
            presence = cv2.bitwise_and(presence, cv2.bitwise_not(hm.astype(np.uint8) * 255))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        presence = cv2.morphologyEx(presence, cv2.MORPH_OPEN, k)
        presence = cv2.morphologyEx(presence, cv2.MORPH_CLOSE, k, iterations=2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(presence, 8)
        best = None
        for c in range(1, n):
            area = stats[c, cv2.CC_STAT_AREA]
            if area < min_area_frac * self.h * self.w:
                continue
            if best is None or area > best[1]:
                best = (c, area)
        if best is None:
            self.mask = np.zeros((self.h, self.w), np.uint8)
        else:
            self.mask = (lab == best[0]).astype(np.uint8) * 255
            kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            self.mask = cv2.dilate(self.mask, kd)
        self._motion_frac = (self.mask > 0).mean()
        return self.mask

    @property
    def motion_frac(self):
        if self._motion_frac is None:
            self.motion_mask()
        return self._motion_frac

    def exclude_masks(self, hand=True, object_=True, hand_dilate=12):
        """Per-frame uint8 masks (0=keep, >0=exclude) marking hand and/or the
        detected moving part, dilated. Used to clean the rotation chain."""
        out = []
        obj = None
        if object_:
            obj = self.motion_mask()
            if obj is not None:
                obj = dilate_mask(obj, EXCLUDE_OBJECT_DILATE)
        for k in range(self.T):
            acc = None
            if hand and self.hand_masks is not None and self.hand_masks[k] is not None:
                acc = dilate_mask(self.hand_masks[k], hand_dilate)
            if obj is not None and obj.any():
                if acc is None:
                    acc = obj.copy()
                else:
                    acc = cv2.max(acc, obj)
            out.append(acc)
        return out

    def _hand_union(self):
        if not self.hand_masks:
            return None
        u = np.zeros((self.h, self.w), np.uint8)
        for m in self.hand_masks:
            if m is not None:
                u = np.maximum(u, m.astype(np.uint8))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        return cv2.dilate(u, k) > 0

    def warped_ref_frames(self):
        """Reference-orientation-aligned frames (rotation removed) as (T,h,w).
        Uses the cached rotation chain (two-pass masked chain if already run)."""
        Hs = self.homographies()
        out = []
        for k in range(self.T):
            out.append(cv2.warpPerspective(self.gray[k], Hs[k],
                                           (self.w, self.h)))
        return np.stack(out)

    def track_points(self, max_points=KLT_MAX_POINTS, min_lifetime=KLT_MIN_LIFETIME):
        """Track good features inside the motion mask on RAW frames (forward and
        backward from the reference frame). Returns list of (T,2) raw scaled-px
        trajectories (NaN where lost)."""
        T, h, w = self.T, self.h, self.w
        self.motion_mask()
        ref_gray = self.gray[self.r]
        mask_ref = self.mask.copy()
        mask_ref = cv2.dilate(mask_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        pts0 = cv2.goodFeaturesToTrack(
            ref_gray, maxCorners=max_points, qualityLevel=0.02,
            minDistance=KLT_MIN_DIST, mask=mask_ref, blockSize=7)
        if pts0 is None:
            return []
        n_pts = len(pts0)
        trajs = np.full((n_pts, T, 2), np.nan, np.float32)
        trajs[:, self.r] = pts0[:, 0]
        lk = dict(winSize=KLT_WIN, maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        def _track(a, b, step):
            # a: starting frame (index), b: ending, step +-1
            alive = list(range(n_pts))
            prev = pts0.reshape(-1, 1, 2)
            k = a
            while (step > 0 and k < b) or (step < 0 and k > b):
                nk = k + step
                cur, st, err = cv2.calcOpticalFlowPyrLK(self.gray[k], self.gray[nk],
                                                        prev, None, **lk)
                good = (st[:, 0] == 1)
                idx = np.array(alive)[good]
                trajs[idx, nk] = cur[good, 0]
                prev = cur[good].reshape(-1, 1, 2)
                alive = [alive[i] for i in np.where(good)[0]]
                k = nk
                if len(prev) == 0:
                    break

        _track(self.r, T - 1, +1)
        _track(self.r, 0, -1)
        keep = []
        for t in trajs:
            valid = ~np.isnan(t[:, 0])
            if valid.sum() / T >= min_lifetime and valid.sum() >= 5:
                keep.append(t)
        self.trajs = keep
        return keep
