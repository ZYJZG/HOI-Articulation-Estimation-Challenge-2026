"""Optional SIFT+essential skip-pair refinement of the rotation chain
(from level2_2b.rot_refine)."""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log_so3(R):
    """Rotation vector from SO(3) matrix."""
    R = np.asarray(R, float)
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-8:
        return np.zeros(3)
    w = ang / (2 * np.sin(ang)) * np.array([R[2, 1] - R[1, 2],
                                            R[0, 2] - R[2, 0],
                                            R[1, 0] - R[0, 1]])
    return w


def exp_so3(w):
    w = np.asarray(w, float)
    ang = np.linalg.norm(w)
    if ang < 1e-8:
        return np.eye(3)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / ang
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def refine_chain(A, skips, x0=None):
    """A: list of (T-1) per-pair rotations A[k] (frame k -> k+1).
    skips: list of (k, d, B) direct estimates B of R(k -> k+d).
    Returns refined per-pair rotations."""
    M = len(A)
    A0 = [np.array(a, float) for a in A]

    def residual(x):
        r = []
        for (k, d, B) in skips:
            C = np.eye(3)
            for i in range(k, k + d):
                C = C @ (A0[i] @ exp_so3(x[3 * i:3 * i + 3]))
            r.extend(log_so3(C.T @ B))
        return np.array(r)

    from scipy.optimize import least_squares
    x0v = np.zeros(3 * M) if x0 is None else x0
    res = least_squares(residual, x0v, method="trf", max_nfev=500)
    return [A0[i] @ exp_so3(res.x[3 * i:3 * i + 3]) for i in range(M)]


if __name__ == "__main__":
    # self-test: create a known chain + skip constraints, check refinement recovers it
    rng = np.random.default_rng(0)
    truth = [exp_so3(rng.normal(0, 0.02, 3)) for _ in range(20)]
    # noisy per-pair observations
    noisy = [exp_so3(log_so3(R) + rng.normal(0, 0.005, 3)) for R in truth]
    # skip constraints (k, d, B) with small noise
    skips = []
    for k in range(0, 17, 2):
        C = np.eye(3)
        for i in range(k, k + 4):
            C = C @ truth[i]
        B = exp_so3(log_so3(C) + rng.normal(0, 0.003, 3))
        skips.append((k, 4, B))
    refined = refine_chain(noisy, skips)
    err0 = np.mean([np.linalg.norm(log_so3(noisy[i].T @ truth[i])) for i in range(20)])
    err1 = np.mean([np.linalg.norm(log_so3(refined[i].T @ truth[i])) for i in range(20)])
    print("self-test: mean per-pair err before=%.4f after=%.4f" % (err0, err1))
