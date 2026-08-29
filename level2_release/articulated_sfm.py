"""Architecture-A dynamic 3D fitting for prismatic joints (from
level2_2c.articulated_sfm, with the R^T/R projection bug already fixed).

Given camera poses in the frame-0 camera coordinate system (``X_cam = R @
X_frame0 + t``) and 2D KLT tracks of points on the moving part, this module
optimises the *shared* sliding direction ``d`` together with each point's
frame-0 position ``X_p`` and per-frame scalar displacements ``s_k``:

    X_{p,k} = X_p + s_k * d          (s_0 = 0)

The only loss is the reprojection error under the known camera poses.  This is
the first step away from the ray-space plane fit and towards articulated SfM:
camera translation now participates explicitly instead of being ignored.

Design notes
------------
1. Projection convention: ``einsum('bij,bj->bi', R, X) + t`` == ``R @ X + t``.
2. Initialisation is one round of alternating least squares on the exact
   bilinear model: ``{X_p}`` and ``{s_k}`` are solved in closed form from the
   ray constraints ``(X_p + s_k d - C_k) x v_k = 0``, alternating with the
   shared direction ``d``.
3. Multi-restart: the optimisation runs from several starting directions and
   keeps the lowest-loss result.  A restart that converges to a very different
   direction lowers the reported confidence (the model is then not decisive).

In the final pipeline this module is a *voting* measurement only (it never
perturbs a good axis by itself).
"""
import numpy as np


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else None


def _initial_point(traj, K, poses):
    """Initialise one 3D point along its middle valid ray (frame-0 coords)."""
    valid = [k for k in range(len(traj)) if not np.isnan(traj[k, 0])]
    if not valid:
        return np.array([0.0, 0.0, 2.0])
    k0 = valid[len(valid) // 2]
    if poses[k0] is None:
        return np.array([0.0, 0.0, 2.0])
    R, t = poses[k0]
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    Kinv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    v = Kinv @ np.array([traj[k0, 0], traj[k0, 1], 1.0])
    v = v / np.linalg.norm(v)
    r = R.T @ v
    C = -R.T @ t
    return C + 1.5 * r


def _als_init(trajs, K, poses, d0, max_rounds=40):
    """Alternating linear least squares init for {X_p, s_k} given direction d0.

    Ray constraint per observation (p, k):
        X_p + s_k d = C_k + lam_{p,k} v_k
    Closed-form alternating updates.  Returns ``(X, s, d)`` numpy arrays or
    None on failure (``d`` is the ALS-refined direction).
    """
    T = len(poses)
    P = len(trajs)

    Kinv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    C = np.zeros((T, 3), dtype=np.float64)
    for k in range(T):
        if poses[k] is None:
            C[k] = np.nan
            continue
        R, t = poses[k]
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        t = np.asarray(t, dtype=np.float64).reshape(3)
        C[k] = -R.T @ t

    # per-observation rays in frame-0 coordinates
    obs_uv = []          # (p, k, u, v)
    for p, tr in enumerate(trajs):
        for k in range(T):
            if np.isnan(tr[k, 0]) or poses[k] is None:
                continue
            obs_uv.append((p, k, tr[k, 0], tr[k, 1]))
    if len(obs_uv) < 6:
        return None

    rows = np.array([(p, k) for p, k, _, _ in obs_uv], dtype=np.int64)
    Ps = rows[:, 0]
    Ks = rows[:, 1]
    uv = np.array([[u, v, 1.0] for _, _, u, v in obs_uv], dtype=np.float64)
    # ray directions in frame-0 coords
    D = np.empty_like(uv)
    for i, (p, k) in enumerate(rows):
        R, _ = poses[k]
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        v = R.T @ (Kinv @ uv[i])
        D[i] = v / np.linalg.norm(v)

    d = np.asarray(d0, dtype=np.float64)
    d = d / np.linalg.norm(d)

    # init X_p from middle-ray heuristic
    X = np.stack([_initial_point(trajs[p], K, poses) for p in range(P)])
    s = np.zeros(T, dtype=np.float64)
    lam = np.zeros(len(rows), dtype=np.float64)

    for _ in range(max_rounds):
        # lam update: project X_p + s_k d onto ray C_k + lam v_k
        resid = X[Ps] + s[Ks][:, None] * d[None, :] - C[Ks]
        lam = np.sum(resid * D, axis=1)
        # X_p update
        newX = X.copy()
        for p in range(P):
            m = Ps == p
            if not m.any():
                continue
            pts = C[Ks[m]] + lam[m, None] * D[m] - s[Ks[m], None] * d[None, :]
            newX[p] = pts.mean(axis=0)
        X = newX
        # s_k update
        news = s.copy()
        for k in range(T):
            m = Ks == k
            if not m.any():
                continue
            news[k] = float(np.mean(np.sum((C[Ks[m]] + lam[m, None] * D[m] - X[Ps[m]]) * d[None, :],
                                           axis=1)))
        s = news
        # d update
        M = C[Ks] + lam[:, None] * D - X[Ps]
        denom = np.sum(s[Ks] ** 2)
        if denom < 1e-12:
            break
        d_new = np.sum(s[Ks][:, None] * M, axis=0) / denom
        n = np.linalg.norm(d_new)
        if n < 1e-10:
            break
        d = d_new / n

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(s)):
        return None
    return X, s, d


def _reproj_loss(Xpk, obs_frame, R_all, t_all, uv, fx, fy, cx, cy):
    """Vectorised smooth_l1 reprojection loss (torch tensors)."""
    import torch
    Xc = torch.einsum('bij,bj->bi', R_all[obs_frame], Xpk) + t_all[obs_frame]
    z = Xc[:, 2].clamp_min(1e-4)
    u = fx * Xc[:, 0] / z + cx
    v = fy * Xc[:, 1] / z + cy
    proj = torch.stack([u, v], dim=1)
    return torch.nn.functional.smooth_l1_loss(proj, uv, reduction="sum", beta=1.0), proj


def _run_restart(d0, X_np, s_np, R_all_np, t_all_np, obs_pt, obs_frame, uv_np,
                 K_np, iterations, lr, device):
    """One Adam optimisation from the given init.  Returns (d, loss, med_px)."""
    import torch

    d_raw = torch.tensor(np.asarray(d0, dtype=np.float64), dtype=torch.float32, device=device)
    X = torch.tensor(X_np, dtype=torch.float32, device=device)
    s_free = torch.tensor(s_np[1:], dtype=torch.float32, device=device)
    s_zero = torch.zeros(1, dtype=torch.float32, device=device)
    R_all = torch.tensor(R_all_np, dtype=torch.float32, device=device)
    t_all = torch.tensor(t_all_np, dtype=torch.float32, device=device)
    obs_pt_t = torch.tensor(obs_pt, dtype=torch.long, device=device)
    obs_frame_t = torch.tensor(obs_frame, dtype=torch.long, device=device)
    uv = torch.tensor(uv_np, dtype=torch.float32, device=device)

    d_raw.requires_grad_(True)
    X.requires_grad_(True)
    s_free.requires_grad_(True)

    fx, fy = float(K_np[0, 0]), float(K_np[1, 1])
    cx, cy = float(K_np[0, 2]), float(K_np[1, 2])

    def s_full():
        return torch.cat([s_zero, s_free], dim=0)

    def compute():
        d = d_raw / d_raw.norm().clamp_min(1e-8)
        Xpk = X[obs_pt_t] + s_full()[obs_frame_t].unsqueeze(1) * d.unsqueeze(0)
        return _reproj_loss(Xpk, obs_frame_t, R_all, t_all, uv, fx, fy, cx, cy)

    initial_loss = float(compute()[0].detach().cpu())
    if not np.isfinite(initial_loss):
        return None

    optimizer = torch.optim.Adam([d_raw, X, s_free], lr=lr)
    for _ in range(iterations):
        optimizer.zero_grad()
        loss, _ = compute()
        if not torch.isfinite(loss):
            break
        loss.backward()
        optimizer.step()

    final_loss, proj = compute()
    final_loss = float(final_loss.detach().cpu())
    if not np.isfinite(final_loss):
        return None
    d = d_raw.detach().cpu().numpy().astype(np.float64)
    d = d / (np.linalg.norm(d) + 1e-12)
    med_px = float(torch.median(torch.norm(proj - uv, dim=1)).detach().cpu())
    return d, final_loss, initial_loss, med_px


def fit_prismatic_3d(trajs, K, poses, init_axis,
                     max_points=80, iterations=300, lr=0.005,
                     min_obs=30, min_med_px=10.0, seed=0, device=None,
                     extra_inits=None, return_info=False):
    """Fit a shared 3D sliding direction.

    Returns ``(d_unit_frame0, confidence)`` or ``(None, 0.0)``.  With
    ``return_info=True`` the diagnostics dict is appended as a third element.
    """
    try:
        import torch  # noqa: F401
    except Exception:
        if return_info:
            return None, 0.0, {}
        return None, 0.0

    if init_axis is None:
        if return_info:
            return None, 0.0, {}
        return None, 0.0

    T = len(trajs[0]) if trajs else 0
    if T < 3 or len(poses) != T:
        if return_info:
            return None, 0.0, {}
        return None, 0.0

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Select longer, more complete trajectories.
    scored = []
    for tid, tr in enumerate(trajs):
        ok = ~np.isnan(tr[:, 0])
        if ok.sum() < 6:
            continue
        valid_pose = sum(1 for k in np.where(ok)[0] if poses[int(k)] is not None)
        if valid_pose < 6:
            continue
        scored.append((float(ok.mean()), valid_pose, tid))
    if len(scored) < 3:
        if return_info:
            return None, 0.0, {}
        return None, 0.0
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    scored = scored[:max_points]
    sel_tids = [x[2] for x in scored]

    # Observation tensors.
    obs_pt, obs_frame, obs_uv = [], [], []
    for p, tid in enumerate(sel_tids):
        tr = trajs[tid]
        for k in range(T):
            if np.isnan(tr[k, 0]) or poses[k] is None:
                continue
            obs_pt.append(p)
            obs_frame.append(k)
            obs_uv.append([tr[k, 0], tr[k, 1]])
    if len(obs_pt) < min_obs:
        if return_info:
            return None, 0.0, {}
        return None, 0.0

    K_np = np.asarray(K, dtype=np.float64)
    R_all_np = np.zeros((T, 3, 3), dtype=np.float64)
    t_all_np = np.zeros((T, 3), dtype=np.float64)
    for k in range(T):
        if poses[k] is None:
            continue
        R, t = poses[k]
        R_all_np[k] = np.asarray(R, dtype=np.float64).reshape(3, 3)
        t_all_np[k] = np.asarray(t, dtype=np.float64).reshape(3)

    # Note: no scale normalisation here.  The translation magnitude is what
    # pins the absolute scale of (X, s); scaling t would push the ALS init far
    # from the right scale and slow convergence (observed in practice).

    poses_norm = [(R_all_np[k], t_all_np[k]) if poses[k] is not None else None
                  for k in range(T)]
    trajs_sel = [trajs[tid] for tid in sel_tids]

    obs_pt_np = np.asarray(obs_pt, dtype=np.int64)
    obs_frame_np = np.asarray(obs_frame, dtype=np.int64)
    uv_np = np.asarray(obs_uv, dtype=np.float64)

    # ------------------------------------------------------------------
    # restarts
    # ------------------------------------------------------------------
    inits = [np.asarray(init_axis, dtype=np.float64)]
    if extra_inits:
        for a in extra_inits:
            if a is None:
                continue
            a = np.asarray(a, dtype=np.float64)
            n = np.linalg.norm(a)
            if n < 1e-10:
                continue
            a = a / n
            # drop duplicates
            if all(float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1)))) > 3.0
                   for b in inits):
                inits.append(a)

    results = []
    for d0 in inits:
        als = _als_init(trajs_sel, K_np, poses_norm, d0)
        if als is None:
            continue
        X_init, s_init, d_als = als
        res = _run_restart(d_als, X_init, s_init, R_all_np, t_all_np,
                           obs_pt_np, obs_frame_np, uv_np, K_np,
                           iterations, lr, dev)
        if res is None:
            continue
        d, final_loss, initial_loss, med_px = res
        results.append({
            "d": d,
            "final_loss": final_loss,
            "initial_loss": initial_loss,
            "med_px": med_px,
            "init": d0,
        })

    if not results:
        if return_info:
            return None, 0.0, {}
        return None, 0.0

    best = min(results, key=lambda r: r["final_loss"])
    d = best["d"]

    # Direction decisiveness: spread of per-restart solutions.
    spread_deg = 0.0
    if len(results) > 1:
        angs = []
        for r in results:
            a = np.degrees(np.arccos(np.clip(abs(r["d"] @ d), -1.0, 1.0)))
            angs.append(a)
        spread_deg = float(np.median(angs))

    # Confidence from median reprojection error and decisiveness.
    conf = float(np.clip(1.0 - best["med_px"] / min_med_px, 0.0, 1.0))
    if spread_deg > 20.0:
        conf *= 0.5
    if best["final_loss"] > best["initial_loss"]:
        conf = 0.0
    if conf <= 0.0:
        if return_info:
            info = {
                "n_restarts": len(results),
                "spread_deg": spread_deg,
                "med_px": best["med_px"],
                "final_loss": best["final_loss"],
                "initial_loss": best["initial_loss"],
            }
            return None, 0.0, info
        return None, 0.0

    info = {
        "n_restarts": len(results),
        "spread_deg": spread_deg,
        "med_px": best["med_px"],
        "final_loss": best["final_loss"],
        "initial_loss": best["initial_loss"],
    }
    if return_info:
        return d, conf, info
    return d, conf
