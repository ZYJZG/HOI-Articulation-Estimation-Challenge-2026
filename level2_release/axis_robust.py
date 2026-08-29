"""Robust prismatic-axis fitting (from level2_2c.axis_robust).

The default ``fit_prismatic`` in level2_2b is a PCA over all trajectory plane
normals.  A few bad KLT trajectories can therefore rotate the estimated sliding
direction substantially.  ``fit_prismatic_ransac`` uses a RANSAC consensus over
plane normals: a valid sliding direction must be orthogonal to every normal, so
two normals determine a candidate direction via their cross product.
"""
import numpy as np

from config import (
    DRAWER_MIN_CONF,
)


def _cov_eigvals(X):
    Xc = X - X.mean(axis=0)
    return np.linalg.eig(np.cov(Xc.T))


def fit_prismatic_ransac(rays, min_trajs=3, n_iter=100,
                         orth_thresh_deg=8.0, seed=0):
    """Fit the sliding direction robustly.

    Parameters
    ----------
    rays : list of (T, 3) arrays, NaN where lost.
    min_trajs : minimum number of valid trajectory normals.
    n_iter : RANSAC iterations.
    orth_thresh_deg : a plane normal is an inlier if the candidate direction is
        this close (in degrees) to being orthogonal to it.

    Returns
    -------
    (d_unit, confidence) or (None, 0.0)
    """
    normals = []
    for r in rays:
        ok = ~np.isnan(r[:, 0])
        if ok.sum() < 6:
            continue
        X = r[ok]
        w, V = _cov_eigvals(X)
        n = V[:, np.argmin(w)]
        n = n / np.linalg.norm(n)
        normals.append(n)

    if len(normals) < min_trajs:
        return None, 0.0

    N = np.asarray(normals, dtype=np.float64)
    orth_thr = float(np.sin(np.deg2rad(orth_thresh_deg)))

    best_d = None
    best_inl = None
    best_score = -np.inf
    rng = np.random.default_rng(seed)

    # Also include the all-data PCA candidate as a fallback.
    w_all, V_all = _cov_eigvals(N)
    candidates = [V_all[:, np.argmin(w_all)]]
    for _ in range(n_iter):
        i, j = rng.choice(len(N), 2, replace=False)
        d = np.cross(N[i], N[j])
        n = np.linalg.norm(d)
        if n < 1e-12:
            continue
        candidates.append(d / n)

    for d0 in candidates:
        d0 = d0 / np.linalg.norm(d0)
        spread = np.abs(N @ d0)
        inl = spread < orth_thr
        n_inl = int(inl.sum())
        if n_inl < min_trajs:
            continue
        # Prefer many inliers, and among those, the smallest mean spread.
        score = n_inl - np.mean(spread[inl])
        if score > best_score:
            best_score = score
            best_d = d0.copy()
            best_inl = inl

    if best_d is None:
        return None, 0.0

    # Refine on the inlier normals with PCA.
    Ni = N[best_inl]
    if len(Ni) >= 2:
        w, V = _cov_eigvals(Ni)
        d = V[:, np.argmin(w)]
        d = d / np.linalg.norm(d)
    else:
        d = best_d

    spread = np.mean(np.abs(Ni @ d))
    conf = float(np.clip(1.0 - spread, 0.0, 1.0))
    return d, conf


def fit_prismatic_ransac_v2(rays, min_trajs=3, n_iter=120,
                            orth_thresh_deg=8.0, seed=0):
    """Weighted/IRLS variant of :func:`fit_prismatic_ransac`.

    Trajectories that live longer and are more planar get higher sampling
    weight and more influence in the final inlier refinement.  This makes the
    estimator more robust to short/occluded tracks than the unweighted RANSAC
    version.
    """
    normals = []
    weights = []
    for r in rays:
        ok = ~np.isnan(r[:, 0])
        m = int(ok.sum())
        if m < 6:
            continue
        X = r[ok]
        Xc = X - X.mean(axis=0)
        w, V = np.linalg.eigh(np.cov(Xc.T))
        n = V[:, np.argmin(w)]
        n = n / np.linalg.norm(n)
        plane_res = float(np.mean(np.abs(X @ n)))
        lifetime = m / max(1, len(r))
        weight = lifetime / (0.02 + plane_res)
        normals.append(n)
        weights.append(weight)

    if len(normals) < min_trajs:
        return None, 0.0

    N = np.asarray(normals, dtype=np.float64)
    W = np.asarray(weights, dtype=np.float64)
    W = W / W.sum()
    orth_thr = float(np.sin(np.deg2rad(orth_thresh_deg)))
    rng = np.random.default_rng(seed)

    best_d = None
    best_inl = None
    best_score = -np.inf

    # All-data weighted PCA candidate, plus random two-normal cross products.
    w_all, V_all = np.linalg.eigh((N * W[:, None]).T @ N)
    candidates = [V_all[:, np.argmin(w_all)]]
    for _ in range(n_iter):
        i, j = rng.choice(len(N), 2, replace=False, p=W)
        d = np.cross(N[i], N[j])
        n = np.linalg.norm(d)
        if n < 1e-12:
            continue
        candidates.append(d / n)

    for d0 in candidates:
        d0 = d0 / np.linalg.norm(d0)
        spread = np.abs(N @ d0)
        inl = spread < orth_thr
        if int(inl.sum()) < min_trajs:
            continue
        score = float(W[inl].sum()) - float(np.sum(W[inl] * spread[inl]))
        if score > best_score:
            best_score = score
            best_d = d0.copy()
            best_inl = inl

    if best_d is None:
        return None, 0.0

    # Weighted refinement over the inlier normals.
    Ni = N[best_inl]
    Wi = W[best_inl]
    Wi = Wi / Wi.sum()
    if len(Ni) >= 2:
        M = (Ni * Wi[:, None]).T @ Ni
        w, V = np.linalg.eigh(M)
        d = V[:, np.argmin(w)]
        d = d / np.linalg.norm(d)
    else:
        d = best_d

    spread = float(np.sum(Wi * np.abs(Ni @ d)))
    conf = float(np.clip(1.0 - spread, 0.0, 1.0))
    return d, conf
