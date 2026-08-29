"""GPU bundle adjustment (from level2_2c.ba_torch).

A full (but lightweight) bundle adjustment implemented in PyTorch: all selected
camera poses and 3D points are optimised simultaneously with the reprojection
error as the only objective (Huber / smooth-L1).  Runs on GPU when available,
falls back to CPU, and is used only as an optional SfM refinement (disabled by
default in ``config.SFM_USE_TORCH_BA``).
"""
import numpy as np


def _skew_batch(w):
    import torch
    B = w.shape[0]
    z = torch.zeros(B, device=w.device, dtype=w.dtype)
    return torch.stack([
        z, -w[:, 2], w[:, 1],
        w[:, 2], z, -w[:, 0],
        -w[:, 1], w[:, 0], z,
    ], dim=1).reshape(B, 3, 3)


def _reproj_errors_np(K, R, t, X, uv):
    Xc = X @ R.T + t.reshape(1, 3)
    u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
    return np.sqrt((u - uv[:, 0]) ** 2 + (v - uv[:, 1]) ** 2)


def bundle_adjust_torch(K, poses, tracks, kps, max_reproj_px=6.0,
                        iterations=150, lr=0.005, max_tracks=800,
                        verbose=False):
    """Run a PyTorch bundle adjustment on the static SfM model.

    Parameters
    ----------
    K : 3x3 numpy array.
    poses : list of (R, t) or None, in the frame-0 camera coordinate frame.
    tracks : list of dicts with ``pt`` and ``obs``.
    kps : list of lists of cv2.KeyPoint.
    max_reproj_px : observations above 2x this error are excluded.
    iterations, lr : optimisation budget.
    max_tracks : maximum number of tracks included in the BA.

    Returns
    -------
    poses, tracks (updated in-place as well).
    """
    import torch

    T = len(poses)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cams = [c for c in range(T) if poses[c] is not None]
    if len(cams) < 3:
        return poses, tracks
    cam_to_col = {c: i for i, c in enumerate(cams)}

    # ------------------------------------------------------------------
    # Select tracks and observations
    # ------------------------------------------------------------------
    scored_tracks = []
    for tid, tr in enumerate(tracks):
        if tr["pt"] is None or len(tr["obs"]) < 2:
            continue
        errs = []
        obs_ok = []
        for c, kp_idx in tr["obs"]:
            if c not in cam_to_col:
                continue
            R, t = poses[c]
            uv = np.asarray(kps[c][kp_idx].pt, dtype=np.float64).reshape(1, 2)
            X = tr["pt"].reshape(1, 3)
            e = _reproj_errors_np(K, R, t, X, uv)[0]
            if e <= 2.0 * max_reproj_px:
                errs.append(e)
                obs_ok.append((c, kp_idx))
        if len(obs_ok) >= 2:
            scored_tracks.append((len(obs_ok), -np.median(errs), tid, obs_ok))

    if not scored_tracks:
        return poses, tracks

    scored_tracks.sort(key=lambda x: (x[0], x[1]), reverse=True)
    scored_tracks = scored_tracks[:max_tracks]

    sel_track_cols = {}
    sel_obs = []
    for row in scored_tracks:
        _, _, tid, obs_ok = row
        col = len(sel_track_cols)
        sel_track_cols[tid] = col
        for c, kp_idx in obs_ok:
            kp = kps[c][kp_idx]
            sel_obs.append((cam_to_col[c], col, kp.pt[0], kp.pt[1]))

    if len(sel_track_cols) < 3 or len(sel_obs) < 8:
        return poses, tracks

    # ------------------------------------------------------------------
    # Build tensors
    # ------------------------------------------------------------------
    C = len(cams)
    P = len(sel_track_cols)
    obs_cam = torch.tensor([o[0] for o in sel_obs], dtype=torch.long, device=device)
    obs_pt = torch.tensor([o[1] for o in sel_obs], dtype=torch.long, device=device)
    uv_obs = torch.tensor([[o[2], o[3]] for o in sel_obs], dtype=torch.float32, device=device)

    rvecs_np = np.zeros((C, 3), dtype=np.float64)
    tvecs_np = np.zeros((C, 3), dtype=np.float64)
    for c in cams:
        R, t = poses[c]
        rvec, _ = __import__("cv2").Rodrigues(R)
        rvecs_np[cam_to_col[c]] = rvec.ravel()
        tvecs_np[cam_to_col[c]] = t.ravel()

    rvec_cam = torch.tensor(rvecs_np, dtype=torch.float32, device=device)
    t_cam = torch.tensor(tvecs_np, dtype=torch.float32, device=device)
    pts = torch.tensor([tracks[tid]["pt"] for tid in sel_track_cols],
                       dtype=torch.float32, device=device)

    # Frame 0 is fixed by zeroing its gradients in the optimisation loop.
    freeze_col = cam_to_col.get(0)
    rvec_cam.requires_grad_(True)
    t_cam.requires_grad_(True)
    pts.requires_grad_(True)

    params = [rvec_cam, t_cam, pts]
    optimizer = torch.optim.Adam([p for p in params if p.requires_grad], lr=lr)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    def compute_loss():
        R = torch.linalg.matrix_exp(_skew_batch(rvec_cam))
        Xc = torch.einsum('bij,bj->bi', R[obs_cam], pts[obs_pt]) + t_cam[obs_cam]
        u = fx * Xc[:, 0] / Xc[:, 2].clamp_min(1e-8) + cx
        v = fy * Xc[:, 1] / Xc[:, 2].clamp_min(1e-8) + cy
        proj = torch.stack([u, v], dim=1)
        return torch.nn.functional.smooth_l1_loss(proj, uv_obs, reduction="sum", beta=1.0)

    initial_loss = float(compute_loss().detach().cpu())
    if not np.isfinite(initial_loss):
        return poses, tracks

    for _ in range(iterations):
        optimizer.zero_grad()
        loss = compute_loss()
        if not torch.isfinite(loss):
            break
        loss.backward()
        if freeze_col is not None:
            with torch.no_grad():
                if rvec_cam.grad is not None:
                    rvec_cam.grad[freeze_col].zero_()
                if t_cam.grad is not None:
                    t_cam.grad[freeze_col].zero_()
        optimizer.step()

    final_loss = float(compute_loss().detach().cpu())
    if not np.isfinite(final_loss) or final_loss > initial_loss:
        if verbose:
            print(f"torch BA skipped (loss {initial_loss:.3f} -> {final_loss:.3f})")
        return poses, tracks

    # ------------------------------------------------------------------
    # Write back
    # ------------------------------------------------------------------
    R_all = torch.linalg.matrix_exp(_skew_batch(rvec_cam)).detach().cpu().numpy()
    t_all = t_cam.detach().cpu().numpy()
    pts_out = pts.detach().cpu().numpy()

    for c in cams:
        col = cam_to_col[c]
        if c == 0:
            # Keep frame 0 exactly canonical.
            poses[c] = (np.eye(3), np.zeros(3))
        else:
            poses[c] = (R_all[col], t_all[col])

    for tid, col in sel_track_cols.items():
        tracks[tid]["pt"] = pts_out[col]

    if verbose:
        print(f"torch BA: {C} cams, {P} pts, {len(sel_obs)} obs, "
              f"loss={initial_loss:.3f} -> {final_loss:.3f}")

    return poses, tracks
