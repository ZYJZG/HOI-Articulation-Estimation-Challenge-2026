"""Minimal static-background SfM for the HOI articulation challenge
(from level2_2c.sfm).

The goal of this module is *not* to be a full SLAM system.  It reconstructs a
sparse point cloud of the static kitchen background and, more importantly,
recovers a consistent set of camera poses ``(R_k, t_k)`` in the frame-0 camera
coordinate system.  The poses are then used by ``build_predictions.py`` to
rotate KLT rays into frame 0 with lower drift than the frame-to-frame ORB chain.

Method
------
1. Extract SIFT features on every sampled frame, restricted to a static mask
   (hand + moving furniture removed).
2. Choose the pair of frames with the most stable epipolar geometry (largest
   median triangulation angle) and reconstruct an initial two-view model.
3. Register the remaining frames with PnP against already reconstructed 3D
   points, growing the point cloud after each registration.
4. Transform the whole model so that camera 0 is the world origin (frame-0
   camera frame).

If the static masks kill too many features or the camera translation is too
small, the reconstruction simply fails and the caller falls back to the
level2_2b ORB-chain geometry.
"""
import math

import cv2
import numpy as np


def _log_so3(R):
    R = np.asarray(R, dtype=np.float64)
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if ang < 1e-8:
        return np.zeros(3)
    w = ang / (2.0 * math.sin(ang)) * np.array([
        R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w


def _exp_so3(w):
    w = np.asarray(w, dtype=np.float64)
    ang = np.linalg.norm(w)
    if ang < 1e-8:
        return np.eye(3)
    K = np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ]) / ang
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _K_from_pose(R, t):
    """3x4 camera matrix [R | t]."""
    Rt = np.hstack([np.asarray(R, dtype=np.float64).reshape(3, 3),
                    np.asarray(t, dtype=np.float64).reshape(3, 1)])
    return Rt


def _project(K, R, t, X):
    """Project 3xN points in the world frame to 2xN pixel coordinates."""
    Xc = np.asarray(R, dtype=np.float64) @ X + np.asarray(t, dtype=np.float64).reshape(3, 1)
    x = K @ Xc
    return x[:2] / x[2]


def _reproj_errors(K, R, t, X, pts2d):
    """Return pixel reprojection errors for one camera."""
    p = _project(K, R, t, X)
    pts = np.asarray(pts2d, dtype=np.float64).reshape(2, -1)
    return np.linalg.norm(p - pts, axis=0)


def _triangulate(K, pose_a, pose_b, pa, pb):
    """Triangulate one point from two poses.

    Parameters
    ----------
    pose_a, pose_b : (R, t) tuples.  X_cam = R @ X_world + t.
    pa, pb : pixel coordinates in the two cameras.

    Returns
    -------
    X : (3,) point in the world frame, or None if the point is not valid.
    """
    Ra, ta = pose_a
    Rb, tb = pose_b
    Pa = K @ _K_from_pose(Ra, ta)
    Pb = K @ _K_from_pose(Rb, tb)
    p1 = np.asarray(pa, dtype=np.float64).reshape(2, 1)
    p2 = np.asarray(pb, dtype=np.float64).reshape(2, 1)
    Xh = cv2.triangulatePoints(Pa, Pb, p1, p2)
    if abs(Xh[3, 0]) < 1e-12:
        return None
    X = Xh[:3, 0] / Xh[3, 0]
    if not np.all(np.isfinite(X)):
        return None
    # positive depth in both cameras
    Xc_a = Ra @ X + ta.reshape(3)
    Xc_b = Rb @ X + tb.reshape(3)
    if Xc_a[2] <= 0 or Xc_b[2] <= 0:
        return None
    return X


class StaticSfM:
    """Sparse SfM on static image regions."""

    def __init__(self, gray_frames, K, static_masks=None,
                 n_sift=4000, match_ratio=0.75, ransac_thresh=1.0,
                 min_inliers=40, min_tri_angle_deg=0.4, max_reproj_px=6.0,
                 refine=True, refine_iterations=2,
                 use_rot_avg=False,
                 use_torch_ba=True, torch_ba_iterations=150, torch_ba_lr=0.005):
        self.T = len(gray_frames)
        self.gray = list(gray_frames)
        self.K = np.asarray(K, dtype=np.float64).copy()
        self.static_masks = static_masks if static_masks is not None else [None] * self.T
        self.n_sift = int(n_sift)
        self.match_ratio = float(match_ratio)
        self.ransac_thresh = float(ransac_thresh)
        self.min_inliers = int(min_inliers)
        self.min_tri_angle_deg = float(min_tri_angle_deg)
        self.max_reproj_px = float(max_reproj_px)
        self.refine = bool(refine)
        self.refine_iterations = int(refine_iterations)
        self.use_rot_avg = bool(use_rot_avg)
        self.use_torch_ba = bool(use_torch_ba)
        self.torch_ba_iterations = int(torch_ba_iterations)
        self.torch_ba_lr = float(torch_ba_lr)

        self.sift = cv2.SIFT_create(self.n_sift)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

        self.kps = [None] * self.T
        self.des = [None] * self.T
        self.poses = [None] * self.T          # (R, t) world -> camera
        self.tracks = []                      # list of dict(pt=..., obs=[(cam, kp_idx), ...])
        self.kp_map = [dict() for _ in range(self.T)]
        self._match_cache = {}

        self.success = False
        self.points = None                    # Nx3 static point cloud in frame0
        self.point_colors = None              # Nx1 grayscale colours

    # ------------------------------------------------------------------
    # feature extraction / matching
    # ------------------------------------------------------------------
    def extract_features(self):
        for k, gray in enumerate(self.gray):
            mask = None
            if self.static_masks[k] is not None:
                m = np.asarray(self.static_masks[k])
                if m.ndim == 2 and m.max() > 0:
                    mask = (m > 0).astype(np.uint8) * 255
            kp, des = self.sift.detectAndCompute(gray, mask)
            if des is None:
                self.kps[k], self.des[k] = [], None
            else:
                self.kps[k] = list(kp)
                self.des[k] = np.asarray(des, dtype=np.float32)

    def _match(self, i, j):
        if (i, j) in self._match_cache:
            return self._match_cache[(i, j)]
        di, dj = self.des[i], self.des[j]
        if di is None or dj is None or len(di) < 2 or len(dj) < 2:
            self._match_cache[(i, j)] = []
            return []
        try:
            m = self.bf.knnMatch(di, dj, k=2)
        except cv2.error:
            self._match_cache[(i, j)] = []
            return []
        good = [x for x, y in m if x.distance < self.match_ratio * y.distance]
        self._match_cache[(i, j)] = good
        # Cache the swapped orientation as well so callers always get
        # DMatch.queryIdx in the first requested image.
        try:
            swapped = [cv2.DMatch(x.trainIdx, x.queryIdx, x.distance) for x in good]
            self._match_cache[(j, i)] = swapped
        except Exception:
            pass
        return good

    def _matched_points(self, i, j, matches):
        p_i = np.float64([self.kps[i][m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        p_j = np.float64([self.kps[j][m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        return p_i, p_j

    # ------------------------------------------------------------------
    # two-view geometry
    # ------------------------------------------------------------------
    def _relative_pose(self, i, j, matches):
        if len(matches) < self.min_inliers:
            return None
        p_i, p_j = self._matched_points(i, j, matches)
        E, mask = cv2.findEssentialMat(p_i, p_j, self.K, cv2.RANSAC,
                                       0.999, self.ransac_thresh)
        if E is None or mask is None:
            return None
        inl = (mask.ravel() == 1)
        n_inl = int(inl.sum())
        if n_inl < self.min_inliers:
            return None
        ok, R, t, _ = cv2.recoverPose(E, p_i, p_j, self.K, mask=mask)
        if not ok:
            return None

        # Median triangulation angle for the inliers.  A small angle means the
        # camera translation is too small for a stable two-view model.
        pose_i = (np.eye(3), np.zeros(3))
        pose_j = (R, t.ravel())
        p1 = p_i.reshape(-1, 2).T
        p2 = p_j.reshape(-1, 2).T
        P_i = self.K @ _K_from_pose(*pose_i)
        P_j = self.K @ _K_from_pose(*pose_j)
        try:
            Xh = cv2.triangulatePoints(P_i, P_j, p1, p2)
        except cv2.error:
            return None
        X = Xh[:3] / Xh[3]
        C_i = np.zeros(3)
        C_j = -R.T @ t.ravel()
        v_i = X - C_i[:, None]
        v_j = X - C_j[:, None]
        n_i = np.linalg.norm(v_i, axis=0)
        n_j = np.linalg.norm(v_j, axis=0)
        valid = (n_i > 1e-10) & (n_j > 1e-10)
        if valid.sum() < 10:
            return None
        cosang = np.sum(v_i * v_j, axis=0) / (n_i * n_j + 1e-12)
        ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        # depth-positive in both cameras
        z_i = X[2]
        z_j = (R @ X + t.ravel().reshape(3, 1))[2]
        valid = valid & (z_i > 0) & (z_j > 0) & np.isfinite(ang)
        if valid.sum() < 10:
            return None
        med_ang = float(np.median(ang[valid]))
        return {"R": R, "t": t.ravel(), "inl": inl, "n_inl": n_inl,
                "med_ang": med_ang, "p_i": p_i, "p_j": p_j}

    # ------------------------------------------------------------------
    # reconstruction
    # ------------------------------------------------------------------
    def _set_pose(self, k, R, t):
        self.poses[k] = (np.asarray(R, dtype=np.float64).reshape(3, 3),
                         np.asarray(t, dtype=np.float64).reshape(3))

    def _triangulate_point(self, pose_i, pose_j, pi, pj):
        X = _triangulate(self.K, pose_i, pose_j, pi, pj)
        if X is None:
            return None
        # reprojection check in both cameras
        e_i = _reproj_errors(self.K, pose_i[0], pose_i[1], X.reshape(3, 1),
                             np.asarray(pi, dtype=np.float64).reshape(2, 1))
        e_j = _reproj_errors(self.K, pose_j[0], pose_j[1], X.reshape(3, 1),
                             np.asarray(pj, dtype=np.float64).reshape(2, 1))
        if e_i[0] > self.max_reproj_px or e_j[0] > self.max_reproj_px:
            return None
        return X

    def _add_track(self, i, j, mi, mj, X):
        tid = len(self.tracks)
        self.tracks.append({"pt": X, "obs": [(i, mi), (j, mj)]})
        self.kp_map[i][mi] = tid
        self.kp_map[j][mj] = tid

    def _add_tracks_from_pair(self, i, j, matches, rel):
        inl = rel["inl"]
        good_idx = [m for m, ok in zip(matches, inl) if ok]
        added = 0
        for m in good_idx:
            mi, mj = m.queryIdx, m.trainIdx
            if mi in self.kp_map[i] or mj in self.kp_map[j]:
                continue
            pi = self.kps[i][mi].pt
            pj = self.kps[j][mj].pt
            X = self._triangulate_point(self.poses[i], self.poses[j], pi, pj)
            if X is not None:
                self._add_track(i, j, mi, mj, X)
                added += 1
        return added

    def _grow_tracks(self, i, k, matches):
        """Use a newly registered camera k to extend existing tracks and add
        new triangulated points against an already registered camera i."""
        for m in matches:
            mi, mk = m.queryIdx, m.trainIdx
            ti = self.kp_map[i].get(mi)
            tk = self.kp_map[k].get(mk)
            if ti is not None and tk is None:
                self.kp_map[k][mk] = ti
                self.tracks[ti]["obs"].append((k, mk))
            elif ti is None and tk is not None:
                self.kp_map[i][mi] = tk
                self.tracks[tk]["obs"].append((i, mi))
            elif ti is None and tk is None:
                pi = self.kps[i][mi].pt
                pk = self.kps[k][mk].pt
                X = self._triangulate_point(self.poses[i], self.poses[k], pi, pk)
                if X is not None:
                    self._add_track(i, k, mi, mk, X)

    def _register_camera(self, k, registered):
        # First try the closest registered cameras by frame index; then, if
        # necessary, all registered cameras.
        ordered = sorted(registered, key=lambda i: abs(i - k))
        tried = set()
        for i in ordered:
            if i in tried:
                continue
            tried.add(i)
            matches = self._match(i, k)
            if len(matches) < 30:
                continue
            obj_pts, img_pts = [], []
            for m in matches:
                if m.queryIdx in self.kp_map[i]:
                    tid = self.kp_map[i][m.queryIdx]
                    pt = self.tracks[tid]["pt"]
                    if pt is not None:
                        obj_pts.append(pt)
                        img_pts.append(self.kps[k][m.trainIdx].pt)
            if len(obj_pts) < 8:
                continue
            obj = np.float64(obj_pts).reshape(-1, 1, 3)
            img = np.float64(img_pts).reshape(-1, 1, 2)
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                obj, img, self.K, None,
                flags=cv2.SOLVEPNP_ITERATIVE,
                iterationsCount=200, reprojectionError=5.0, confidence=0.99)
            if not ok or rvec is None:
                continue
            # Refine with all points, then with inliers only.
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, self.K, None,
                flags=cv2.SOLVEPNP_ITERATIVE, useExtrinsicGuess=True,
                rvec=rvec, tvec=tvec)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
            err = np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
            inl = err < 6.0
            if int(inl.sum()) < 8:
                continue
            obj_in = obj[inl]
            img_in = img[inl]
            ok, rvec, tvec = cv2.solvePnP(
                obj_in, img_in, self.K, None,
                flags=cv2.SOLVEPNP_ITERATIVE, useExtrinsicGuess=True,
                rvec=rvec, tvec=tvec)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rvec)
            self._set_pose(k, R, tvec.ravel())
            self._grow_tracks(i, k, matches)
            return True
        return False

    def initialize(self):
        self.extract_features()
        # Candidate pairs for the initial two-view model.  We always prefer a
        # pair that involves frame 0; if none has enough parallax, we fall back
        # to any promising pair and register frame 0 later.
        cands = []
        for j in range(1, self.T):
            cands.append((0, j))
        for i in range(0, self.T - 3, 3):
            cands.append((i, i + 3))
        for i in range(0, self.T - 6, 6):
            cands.append((i, i + 6))
        # de-duplicate, keep i<j
        seen = set()
        unique = []
        for i, j in cands:
            if i > j:
                i, j = j, i
            if i == j or (i, j) in seen:
                continue
            seen.add((i, j))
            unique.append((i, j))

        best = None
        for i, j in unique:
            matches = self._match(i, j)
            rel = self._relative_pose(i, j, matches)
            if rel is None:
                continue
            if rel["n_inl"] < self.min_inliers:
                continue
            score = rel["med_ang"]
            if score < self.min_tri_angle_deg:
                continue
            if best is None or score > best["score"]:
                best = {"i": i, "j": j, "rel": rel, "matches": matches, "score": score}

        if best is None:
            return False
        i, j, rel, matches = best["i"], best["j"], best["rel"], best["matches"]
        self._set_pose(i, np.eye(3), np.zeros(3))
        self._set_pose(j, rel["R"], rel["t"])
        self._add_tracks_from_pair(i, j, matches, rel)
        return True

    def run(self):
        if self.T < 3:
            return False
        if not self.initialize():
            return False

        registered = [k for k in range(self.T) if self.poses[k] is not None]
        for _ in range(self.T * 3):
            if len(registered) == self.T:
                break
            progressed = False
            for k in range(self.T):
                if self.poses[k] is not None:
                    continue
                if self._register_camera(k, registered):
                    progressed = True
                    registered = [k for k in range(self.T) if self.poses[k] is not None]
            if not progressed:
                break

        if self.poses[0] is None:
            return False
        if len([p for p in self.poses if p is not None]) < 3:
            return False

        self._align_to_frame0()
        if self.refine:
            self._refine_model()
            if self.use_rot_avg:
                self._refine_rotations_avg()
            if self.use_torch_ba:
                self._refine_model_torch()
        self._build_pointcloud()
        self.success = True
        return True

    def _align_to_frame0(self):
        R0, t0 = self.poses[0]
        R0 = np.asarray(R0, dtype=np.float64).reshape(3, 3)
        t0 = np.asarray(t0, dtype=np.float64).reshape(3)
        for k in range(self.T):
            if self.poses[k] is None:
                continue
            Rk, tk = self.poses[k]
            Rk = np.asarray(Rk, dtype=np.float64).reshape(3, 3)
            tk = np.asarray(tk, dtype=np.float64).reshape(3)
            R_new = Rk @ R0.T
            t_new = tk - R_new @ t0
            self.poses[k] = (R_new, t_new)
        # Transform the point cloud as well.
        for tr in self.tracks:
            tr["pt"] = R0 @ tr["pt"] + t0

    def _refine_model(self):
        """Alternating SfM/SLAM-style refinement.

        This is a lightweight bundle-adjustment substitute:
          1. Motion-only BA: refine every camera (except frame 0) with
             ``solvePnPRefineLM`` using all of its 3D-2D observations.
          2. Structure refinement: re-triangulate every track from the pair of
             observations with the largest triangulation angle, and keep the
             new point if it lowers the median reprojection error.
        """
        for _ in range(max(1, self.refine_iterations)):
            # ----------------------------------------------------------
            # Camera refinement (motion-only BA)
            # ----------------------------------------------------------
            for cam in range(self.T):
                if self.poses[cam] is None or cam == 0:
                    continue
                obj_pts, img_pts = [], []
                for tr in self.tracks:
                    if tr["pt"] is None:
                        continue
                    for c, kp_idx in tr["obs"]:
                        if c == cam:
                            obj_pts.append(tr["pt"])
                            kp = self.kps[cam][kp_idx]
                            img_pts.append(kp.pt)
                            break
                if len(obj_pts) < 6:
                    continue
                obj = np.float64(obj_pts).reshape(-1, 1, 3)
                img = np.float64(img_pts).reshape(-1, 1, 2)
                R, t = self.poses[cam]
                rvec, _ = cv2.Rodrigues(R)
                try:
                    res = cv2.solvePnPRefineLM(
                        obj, img, self.K, None, rvec, t.reshape(3, 1))
                    if res is None:
                        continue
                    if isinstance(res, (tuple, list)) and len(res) == 3:
                        _, rvec2, tvec2 = res
                    else:
                        rvec2, tvec2 = res
                except cv2.error:
                    continue
                R2, _ = cv2.Rodrigues(rvec2)
                self.poses[cam] = (R2, tvec2.reshape(3))

            # ----------------------------------------------------------
            # Point refinement (re-triangulation)
            # ----------------------------------------------------------
            for tr in self.tracks:
                if tr["pt"] is None:
                    continue
                obs = []
                for c, kp_idx in tr["obs"]:
                    if self.poses[c] is None:
                        continue
                    obs.append((c, kp_idx))
                if len(obs) < 2:
                    continue
                # Pick the two observations with the largest triangulation
                # angle at the current 3D point.
                best = None
                old_X = tr["pt"]
                for a in range(len(obs)):
                    c1, kp1 = obs[a]
                    R1, t1 = self.poses[c1]
                    C1 = -R1.T @ t1
                    for b in range(a + 1, len(obs)):
                        c2, kp2 = obs[b]
                        R2, t2 = self.poses[c2]
                        C2 = -R2.T @ t2
                        v1 = C1 - old_X
                        v2 = C2 - old_X
                        n1 = np.linalg.norm(v1)
                        n2 = np.linalg.norm(v2)
                        if n1 < 1e-10 or n2 < 1e-10:
                            continue
                        ang = np.degrees(np.arccos(np.clip(
                            float(v1 @ v2) / (n1 * n2), -1.0, 1.0)))
                        if best is None or ang > best[0]:
                            best = (ang, c1, kp1, c2, kp2)
                if best is None or best[0] < 0.2:
                    continue
                _, c1, kp1, c2, kp2 = best
                p1 = self.kps[c1][kp1].pt
                p2 = self.kps[c2][kp2].pt
                X_new = self._triangulate_point(self.poses[c1], self.poses[c2], p1, p2)
                if X_new is None:
                    continue
                # Keep the new point if it does not increase reprojection error.
                errs_old = []
                errs_new = []
                for c, kp_idx in obs:
                    kp = self.kps[c][kp_idx]
                    R, t = self.poses[c]
                    e_old = _reproj_errors(self.K, R, t, old_X.reshape(3, 1),
                                           np.asarray(kp.pt, dtype=np.float64).reshape(2, 1))[0]
                    e_new = _reproj_errors(self.K, R, t, X_new.reshape(3, 1),
                                           np.asarray(kp.pt, dtype=np.float64).reshape(2, 1))[0]
                    errs_old.append(e_old)
                    errs_new.append(e_new)
                if np.median(errs_new) <= np.median(errs_old):
                    tr["pt"] = X_new

    def _refine_rotations_avg(self):
        """Rotation averaging over SIFT relative-rotation constraints."""
        from scipy.optimize import least_squares

        registered = [k for k in range(self.T) if self.poses[k] is not None]
        if len(registered) < 4:
            return

        pairs = []
        for i in range(self.T):
            if self.poses[i] is None:
                continue
            for d in (1, 3, 6):
                j = i + d
                if j >= self.T or self.poses[j] is None:
                    continue
                matches = self._match(i, j)
                if len(matches) < 30:
                    continue
                p_i, p_j = self._matched_points(i, j, matches)
                try:
                    E, mask = cv2.findEssentialMat(
                        p_i, p_j, self.K, cv2.RANSAC, 0.999, self.ransac_thresh)
                    if E is None or mask is None or int(mask.sum()) < 30:
                        continue
                    ok, R_rel, _, _ = cv2.recoverPose(E, p_i, p_j, self.K, mask=mask)
                except cv2.error:
                    continue
                if ok:
                    pairs.append((i, j, np.asarray(R_rel, dtype=np.float64)))

        if len(pairs) < 5:
            return

        cam_to_col = {c: i for i, c in enumerate(registered)}
        R0 = [np.asarray(self.poses[c][0], dtype=np.float64) for c in registered]
        n_opt = len(registered) - 1
        x0 = np.zeros(3 * n_opt)

        def residuals(x):
            R = [np.eye(3) for _ in registered]
            k = 0
            for idx, c in enumerate(registered):
                if c == 0:
                    continue
                R[idx] = R0[idx] @ _exp_so3(x[3 * k:3 * k + 3])
                k += 1
            res = []
            for i, j, R_rel in pairs:
                Rij = R[cam_to_col[j]] @ R[cam_to_col[i]].T
                res.extend(_log_so3(R_rel.T @ Rij))
            return np.asarray(res)

        try:
            result = least_squares(residuals, x0, method="trf",
                                   loss="soft_l1", f_scale=0.02, max_nfev=80)
        except Exception:
            return

        k = 0
        for c in registered:
            if c == 0:
                continue
            delta = result.x[3 * k:3 * k + 3]
            R, t = self.poses[c]
            R_new = np.asarray(R, dtype=np.float64) @ _exp_so3(delta)
            self.poses[c] = (R_new, np.asarray(t, dtype=np.float64))
            k += 1

    def _refine_model_torch(self):
        """GPU full bundle adjustment (fallback: CPU)."""
        try:
            from ba_torch import bundle_adjust_torch
            bundle_adjust_torch(
                self.K, self.poses, self.tracks, self.kps,
                max_reproj_px=self.max_reproj_px,
                iterations=self.torch_ba_iterations,
                lr=self.torch_ba_lr,
                verbose=False)
        except Exception:
            # BA is an optional refinement; never let it break the SfM stage.
            pass

    def _build_pointcloud(self):
        pts = []
        cols = []
        for tr in self.tracks:
            X = tr["pt"]
            if X is None:
                continue
            # Filter tracks that are inconsistent with the final poses.
            errs = []
            for cam, kp_idx in tr["obs"]:
                if self.poses[cam] is None:
                    continue
                R, t = self.poses[cam]
                kp = self.kps[cam][kp_idx]
                e = _reproj_errors(self.K, R, t, X.reshape(3, 1),
                                   np.asarray(kp.pt, dtype=np.float64).reshape(2, 1))
                errs.append(e[0])
            if not errs or np.median(errs) > self.max_reproj_px:
                continue
            pts.append(X)
            cam0, kp0 = tr["obs"][0]
            x, y = self.kps[cam0][kp0].pt
            h, w = self.gray[cam0].shape
            xi = int(round(min(max(x, 0), w - 1)))
            yi = int(round(min(max(y, 0), h - 1)))
            cols.append(self.gray[cam0][yi, xi])
        if pts:
            self.points = np.vstack(pts).astype(np.float64)
            self.point_colors = np.asarray(cols, dtype=np.uint8)
        else:
            self.points = np.empty((0, 3), dtype=np.float64)
            self.point_colors = np.empty((0,), dtype=np.uint8)

    def write_ply(self, path):
        if self.points is None or len(self.points) == 0:
            return False
        with open(path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(self.points)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for X, g in zip(self.points, self.point_colors):
                f.write(f"{X[0]:.6f} {X[1]:.6f} {X[2]:.6f} {g} {g} {g}\n")
        return True

    def registered_count(self):
        return len([p for p in self.poses if p is not None])
