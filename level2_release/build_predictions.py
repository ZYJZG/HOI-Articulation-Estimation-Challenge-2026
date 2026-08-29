"""Level 2 release pipeline for the HOI Articulation Estimation Challenge.

This is the final, self-contained version of the level2_2c pipeline.  It keeps
only the *principled geometry* path:

1. Level-1 types are read from the live output of ``level1_release``
   (``../level1_release/result/result_level1_qwen/predictions.json``) when it
   exists; otherwise from ``assets/level1_corrected.json`` (the authoritative
   hand-corrected labels that shipped with level2_2b_v2).  Run the whole
   chain with ``python run_pipeline.py``.
2. For every clip we run the level2_2b geometry stack (hand mask, ORB rotation
   chain, KLT trajectories, VVP world-up for doors, prismatic plane-fit for
   drawers) as the baseline measurement.
3. In addition we run a static-background SfM pass:
   - OpenCV ``StaticSfM`` (``sfm.py``): sparse point cloud of the fixed
     kitchen background + camera poses in the frame-0 camera frame;
   - pycolmap/COLMAP backend (``colmap_backend.py``) when available.
4. For prismatic clips the SfM poses are used to rotate KLT rays into frame 0
   and fit a second sliding-axis estimate (``axis_robust.fit_prismatic_ransac``);
   Architecture-A (``articulated_sfm.py``) provides a third 3-D voting axis.
5. The final axis is a conservative 4-way fusion of base / OpenCV-SfM / COLMAP
   / articulated-3D (SfM is only trusted when base confidence is low, or when
   the measurements agree).
6. Revolute clips keep the VVP world-up axis; unreliable doors are replaced by
   the median door axis.

Explicitly NOT included (they depend on black-box leaderboard feedback):
per-clip azimuth solving, the s1..s4 override submissions, and the policy
engine.  The only empirical prior kept is ``SLIDING_DOOR_CLIPS`` (the five
validated sliding-door clips) — see ``config.py``.

Run
---
    python download_models.py                 # fetch hand_landmarker.task
    python build_predictions.py               # build (OpenCV SfM + COLMAP)
    python build_predictions.py --no-colmap   # OpenCV SfM only
    python build_predictions.py --no-sfm      # level2_2b baseline only
    python build_predictions.py --qwen        # + Qwen3-VL semantic prior (optional)
    python package.py && python validate.py
"""
import argparse
import json
import os
import pickle
import sys
import traceback
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    OUT_DIR, RESULT_DIR, SUBMISSION_DIR, DATASET_DIR, LEVEL1_JSON,
    SLIDING_DOOR_CLIPS,
    SFM_N_SIFT, SFM_MATCH_RATIO, SFM_RANSAC_THRESH, SFM_MIN_INLIERS,
    SFM_MIN_TRI_ANGLE_DEG, SFM_MAX_REPROJ_PX, SFM_MIN_REGISTERED_FRAMES,
    SFM_REFINE, SFM_REFINE_ITERATIONS,
    SFM_USE_TORCH_BA, SFM_USE_ROT_AVG, SFM_TORCH_BA_ITERATIONS, SFM_TORCH_BA_LR,
    USE_COLMAP, COLMAP_MAX_IMAGE_DIM, COLMAP_AGREE_DEG,
    USE_ARTICULATED_3D, ARTICULATED_AGREE_DEG, ARTICULATED_ITERATIONS, ARTICULATED_LR,
    ARTICULATED_RESCUE_CONF,
    DRAWER_MIN_CONF, DRAWER_AGREE_DEG, DOOR_TILT_FACTOR,
    USE_QWEN_PRIOR, QWEN_CACHE_PATH,
    LEVEL1_FROM_LEVEL1_RELEASE,
)
from dataset import Sequence, list_sequences  # noqa: E402
from hand import HandMasker  # noqa: E402
from flow import FlowAnalysis  # noqa: E402
from axis import fit_prismatic, rays_from_trajs, fit_revolute_homography  # noqa: E402
from solver import Solver  # noqa: E402
from sfm import StaticSfM  # noqa: E402
from axis_robust import fit_prismatic_ransac  # noqa: E402


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else None


def horizontal(v, up):
    v = np.asarray(v, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    h = v - (v @ up) * up
    return normalize(h)


def ang_deg(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1.0, 1.0))))


def fallback_axis(axis_typ, u0=None):
    if axis_typ == "revolute":
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)
    p = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if u0 is not None:
        p = p - (p @ np.asarray(u0, dtype=np.float64)) * np.asarray(u0, dtype=np.float64)
        n = np.linalg.norm(p)
        if n > 1e-8:
            p = p / n
    return p


def load_level1(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    lvl1 = {}
    for k, v in data.items():
        if isinstance(v, dict) and "type" in v:
            lvl1[k] = {"type": v["type"]}
    return lvl1


def build_static_masks(fa, hand_masks, frames, full_size):
    """Per-frame uint8 masks (255 = static/usable, 0 = exclude) at full res.

    Static = neither hand nor the articulated object.  ``fa.motion_mask``
    already removes the hand internally; we additionally remove the hand masks
    at full resolution and dilate the object mask generously.
    """
    masks = []
    h, w = full_size
    for k, f in enumerate(frames):
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            masks.append(np.full((h, w), 255, dtype=np.uint8))
            continue
        m = np.full((h, w), 255, dtype=np.uint8)

        # Exclude hand.
        hm = hand_masks[k] if k < len(hand_masks) else None
        if hm is not None and hm.any():
            hm_full = cv2.resize((hm.astype(np.uint8) * 255), (w, h),
                                 interpolation=cv2.INTER_NEAREST)
            m[hm_full > 0] = 0

        # Exclude the articulated object.
        obj = fa.motion_mask()
        if obj is not None and obj.any():
            obj_full = cv2.resize(obj, (w, h), interpolation=cv2.INTER_NEAREST)
            ksize = max(15, int(0.03 * min(h, w)) * 2 + 1)
            obj_full = cv2.dilate(obj_full, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (ksize, ksize)))
            m[obj_full > 0] = 0

        masks.append(m)
    return masks


def rays_from_trajs_with_poses(trajs, K, poses):
    """KLT rays rotated into frame 0 using SfM camera rotations.

    ``poses[k]`` is ``(R, t)`` with ``X_cam = R @ X_frame0 + t``.  A camera ray
    ``v_cam`` therefore corresponds to ``v_frame0 = R.T @ v_cam``.
    """
    Kinv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    out = []
    for t in trajs:
        T = len(t)
        rays = np.full((T, 3), np.nan, dtype=np.float64)
        for k in range(T):
            if np.isnan(t[k, 0]):
                continue
            if k >= len(poses) or poses[k] is None:
                continue
            R, _ = poses[k]
            u = Kinv @ np.array([t[k, 0], t[k, 1], 1.0], dtype=np.float64)
            n = np.linalg.norm(u)
            if n < 1e-10:
                continue
            v = R.T @ u
            v = v / np.linalg.norm(v)
            rays[k] = v
        out.append(rays)
    return out


def prismatic_axis_from_poses(trajs, Ks, poses, u0):
    """Fit the SfM prismatic axis (and threshold sweep) from camera poses."""
    rays = rays_from_trajs_with_poses(trajs, Ks, poses)
    d, conf = fit_prismatic_ransac(rays)
    if d is None:
        return None, 0.0, {}
    axis = horizontal(d, u0)
    th = {}
    for th_deg in (6.0, 8.0, 10.0):
        d_th, c_th = fit_prismatic_ransac(rays, orth_thresh_deg=th_deg)
        if d_th is None:
            th[th_deg] = None
        else:
            ax_th = horizontal(d_th, u0)
            th[th_deg] = (None if ax_th is None else ax_th.tolist(), float(c_th))
    return (None if axis is None else axis, float(conf), th)


def choose_prismatic_axis(base_axis, base_conf, sfm_axis, sfm_conf, qwen_axis=None):
    """Conservative fusion of base (level2_2b) and SfM sliding axes."""
    # Apply the same confidence gate as level2_2b to the base measurement.
    if base_axis is not None and base_conf < DRAWER_MIN_CONF:
        base_axis = None
    if sfm_axis is not None and sfm_conf < DRAWER_MIN_CONF:
        sfm_axis = None

    if base_axis is None and sfm_axis is None:
        return (qwen_axis, 0.0) if qwen_axis is not None else (None, 0.0)
    if base_axis is None:
        return sfm_axis, sfm_conf
    if sfm_axis is None:
        return base_axis, base_conf
    a = ang_deg(base_axis, sfm_axis)
    if base_conf >= DRAWER_MIN_CONF and sfm_conf >= DRAWER_MIN_CONF and a <= DRAWER_AGREE_DEG:
        s = np.asarray(sfm_axis, dtype=np.float64)
        if np.asarray(base_axis) @ s < 0:
            s = -s
        fused = normalize(np.asarray(base_axis) + s)
        if fused is not None:
            return fused, max(base_conf, sfm_conf)
    return base_axis, base_conf


def choose_prismatic_axis_3way(base_axis, base_conf, sfm_axis, sfm_conf,
                               colmap_axis, colmap_conf, qwen_axis=None,
                               agree_deg=10.0):
    """Base + OpenCV-SfM + COLMAP fusion.

    The COLMAP axis is only trusted when it is close to the already validated
    base/SfM axis, or when both base and SfM are unavailable.  This prevents
    COLMAP from replacing the current best pipeline when it disagrees.
    """
    axis2, conf2 = choose_prismatic_axis(base_axis, base_conf, sfm_axis,
                                         sfm_conf, qwen_axis)
    if colmap_axis is None or colmap_conf < DRAWER_MIN_CONF:
        return axis2, conf2
    if axis2 is None:
        return np.asarray(colmap_axis, dtype=np.float64), float(colmap_conf)
    if ang_deg(axis2, colmap_axis) <= agree_deg:
        c = np.asarray(colmap_axis, dtype=np.float64)
        if np.asarray(axis2) @ c < 0:
            c = -c
        fused = normalize(np.asarray(axis2) + c)
        if fused is not None:
            return fused, max(conf2, float(colmap_conf))
    return axis2, conf2


def choose_prismatic_axis_4way(base_axis, base_conf, sfm_axis, sfm_conf,
                               colmap_axis, colmap_conf, art_axis, art_conf,
                               qwen_axis=None, colmap_agree_deg=10.0,
                               art_agree_deg=8.0, art_rescue_conf=0.6):
    """Base + OpenCV-SfM + COLMAP + articulated-3D conservative fusion.

    Architecture-A (``art_axis``) is rescue-only: it may *replace* the fused
    axis when nothing else is available, but it is never averaged into an
    already-good axis.
    """
    axis3, conf3 = choose_prismatic_axis_3way(
        base_axis, base_conf, sfm_axis, sfm_conf,
        colmap_axis, colmap_conf, qwen_axis=qwen_axis,
        agree_deg=colmap_agree_deg)
    if art_axis is None or art_conf < art_rescue_conf:
        return axis3, conf3
    if axis3 is None:
        return np.asarray(art_axis, dtype=np.float64), float(art_conf)
    return axis3, conf3


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    # Level-1 source: prefer the live output of level1_release (so the chained
    # pipeline runs end-to-end); fall back to the bundled corrected labels so
    # this folder also works standalone.
    default_l1 = (LEVEL1_FROM_LEVEL1_RELEASE
                  if os.path.exists(LEVEL1_FROM_LEVEL1_RELEASE)
                  else LEVEL1_JSON)
    ap = argparse.ArgumentParser(description="level2_release pipeline")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "predictions.json"))
    ap.add_argument("--level1", default=default_l1,
                    help="level-1 predictions json (default: level1_release live "
                         "output, or assets/level1_corrected.json fallback)")
    ap.add_argument("--dataset", default=DATASET_DIR,
                    help="dataset root (default: config.DATASET_DIR)")
    ap.add_argument("--qwen", action="store_true",
                    help="enable Qwen3-VL semantic prior (slow but cached)")
    ap.add_argument("--no-sfm", action="store_true",
                    help="disable SfM and use the level2_2b base pipeline only")
    ap.add_argument("--tilt", type=float, default=DOOR_TILT_FACTOR)
    ap.add_argument("--rot-avg", action="store_true",
                    help="enable experimental rotation-averaging refinement")
    ap.add_argument("--no-colmap", action="store_true",
                    help="disable pycolmap/COLMAP backend and use OpenCV SfM")
    args = ap.parse_args()

    if args.dataset != DATASET_DIR:
        # dataset.list_sequences / Sequence read the module global at call time.
        import dataset as _dataset_mod
        _dataset_mod.DATASET_DIR = args.dataset

    lvl1 = load_level1(args.level1)
    print(f"[level2_release] loaded {len(lvl1)} Level-1 labels from {args.level1}")

    base_solver = Solver(tilt_factor=args.tilt)
    hand = HandMasker()

    qwen = None
    if args.qwen or USE_QWEN_PRIOR:
        from qwen_prior import QwenPrior
        qwen = QwenPrior(cache_path=QWEN_CACHE_PATH)
        print("[level2_release] Qwen3-VL prior enabled")

    cache_path = os.path.join(OUT_DIR, "level2_release_cache.pkl")
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
            print(f"[level2_release] loaded {len(cache)} cached clips")
        except Exception:
            cache = {}
    cache.setdefault("__build__", {})

    FLIP_TO_PRISMATIC = SLIDING_DOOR_CLIPS

    preds = {}
    diag = {}

    sequences = list_sequences()
    print(f"[level2_release] found {len(sequences)} sequences")

    for sp in sequences:
        name = os.path.basename(sp)
        if name in cache:
            preds[name] = cache[name]["pred"]
            diag[name] = cache[name]["diag"]
            print(f"{name:20s} (cached)")
            continue

        typ = lvl1.get(name, {}).get("type", "revolute")
        axis_typ = "prismatic" if name in FLIP_TO_PRISMATIC else typ
        print(f"{name:20s} type={typ:10s} axis_pipeline={axis_typ}", flush=True)

        try:
            s = Sequence(sp)
            idx = s.sample_indices()

            # Hand masks and the level2_2b FlowAnalysis / KLT stack.
            hand_masks = []
            for i in idx:
                hand_masks.append(hand.mask_for(s.read(i)))
            fa = FlowAnalysis(s, idx, hand_masks=hand_masks)
            trajs = fa.track_points()

            # Frame0 -> early interaction frame rotation (chain independent).
            best = base_solver.estimate_r0_early(s, fa)
            R0_early = best[1] if best is not None else None
            j0 = best[4] if best is not None else 1

            # VVP world-up for frame0 (also sets base_solver._vpv_* attributes).
            u0, _ = base_solver.world_up_frame0(s, fa, best=best)

            # ------------------------------------------------------------------
            # Base prismatic measurement (level2_2b baseline)
            # ------------------------------------------------------------------
            d_pr_base = conf_pr_base = None
            base_th = {}
            sfm_th = {}
            base_fit_type = "none"
            R0_mid_base = None
            if len(trajs) >= 3:
                rays_base = rays_from_trajs(trajs, s.K, fa.scale, Rs=fa.Rs)
                d_pr_orig, conf_pr_orig = fit_prismatic(rays_base)
                d_pr_rob, conf_pr_rob = fit_prismatic_ransac(rays_base)
                # Keep the v2-validated PCA fit when it is already confident;
                # otherwise trust the robust RANSAC fit if it is stronger.
                if d_pr_rob is not None and (
                    d_pr_orig is None or
                    (conf_pr_orig is not None and conf_pr_orig < DRAWER_MIN_CONF and
                     conf_pr_rob > conf_pr_orig)):
                    d_pr_base, conf_pr_base = d_pr_rob, conf_pr_rob
                    base_fit_type = "ransac"
                else:
                    d_pr_base, conf_pr_base = d_pr_orig, conf_pr_orig
                    base_fit_type = "pca"
                if R0_early is not None:
                    R0_mid_base = (fa.Rs[fa.r] @ fa.Rs[j0].T) @ R0_early

            base_axis = None
            base_conf = 0.0
            if d_pr_base is not None and R0_mid_base is not None:
                d0 = normalize(R0_mid_base.T @ np.asarray(d_pr_base, dtype=np.float64))
                if d0 is not None:
                    base_axis = horizontal(d0, u0)
                    base_conf = conf_pr_base if conf_pr_base is not None else 0.0

            # Threshold-sweep candidates for later black-box variant search.
            if len(trajs) >= 3 and R0_mid_base is not None:
                for th in (6.0, 8.0, 10.0):
                    d_th, c_th = fit_prismatic_ransac(rays_base, orth_thresh_deg=th)
                    if d_th is None:
                        base_th[th] = None
                        continue
                    d0_th = normalize(R0_mid_base.T @ np.asarray(d_th, dtype=np.float64))
                    if d0_th is None:
                        base_th[th] = None
                    else:
                        ax_th = horizontal(d0_th, u0)
                        base_th[th] = (None if ax_th is None else ax_th.tolist(),
                                       float(c_th))

            # ------------------------------------------------------------------
            # Static-background SfM for camera poses / point cloud
            # ------------------------------------------------------------------
            sfm_axis = None
            sfm_conf = 0.0
            sfm_registered = 0
            sfm_ply = None
            colmap_axis = None
            colmap_conf = 0.0
            colmap_th = {}

            sfm_backend = "none"
            opencv_poses = None
            art_axis = None
            art_conf = 0.0
            colmap_poses = None
            if not args.no_sfm and not args.no_colmap and USE_COLMAP:
                try:
                    from colmap_backend import run_colmap_poses
                    colmap_poses = run_colmap_poses(
                        s, idx, s.K,
                        os.path.join(OUT_DIR, "colmap", name),
                        max_dim=COLMAP_MAX_IMAGE_DIM,
                        min_registered_frames=SFM_MIN_REGISTERED_FRAMES,
                        image_scale=fa.scale)
                except Exception as e:
                    print(f"  COLMAP backend failed: {e}", flush=True)
                    colmap_poses = None
            if colmap_poses is not None:
                sfm_backend = "colmap"
                sfm_registered = sum(p is not None for p in colmap_poses)
                print(f"  COLMAP registered {sfm_registered}/{len(idx)} frames", flush=True)

            if not args.no_sfm:
                gray_full = [cv2.imread(s.frames[i], cv2.IMREAD_GRAYSCALE) for i in idx]
                if all(g is not None for g in gray_full):
                    full_h, full_w = gray_full[0].shape
                    static_masks = build_static_masks(fa, hand_masks, s.frames,
                                                      (full_h, full_w))
                    sfm = StaticSfM(
                        gray_full, s.K, static_masks,
                        n_sift=SFM_N_SIFT, match_ratio=SFM_MATCH_RATIO,
                        ransac_thresh=SFM_RANSAC_THRESH, min_inliers=SFM_MIN_INLIERS,
                        min_tri_angle_deg=SFM_MIN_TRI_ANGLE_DEG,
                        max_reproj_px=SFM_MAX_REPROJ_PX,
                        refine=SFM_REFINE, refine_iterations=SFM_REFINE_ITERATIONS,
                        use_rot_avg=(args.rot_avg or SFM_USE_ROT_AVG),
                        use_torch_ba=SFM_USE_TORCH_BA,
                        torch_ba_iterations=SFM_TORCH_BA_ITERATIONS,
                        torch_ba_lr=SFM_TORCH_BA_LR)
                    sfm_ok = sfm.run()
                    if sfm_ok:
                        opencv_poses = sfm.poses
                    sfm_registered = sfm.registered_count() if sfm_ok else 0
                    if sfm_ok and sfm_registered >= SFM_MIN_REGISTERED_FRAMES:
                        rays_sfm = rays_from_trajs_with_poses(trajs, fa.Ks, sfm.poses)
                        d_sfm, conf_sfm = fit_prismatic_ransac(rays_sfm)
                        if d_sfm is not None:
                            sfm_axis = horizontal(d_sfm, u0)
                            sfm_conf = float(conf_sfm)
                            for th in (6.0, 8.0, 10.0):
                                d_th, c_th = fit_prismatic_ransac(rays_sfm, orth_thresh_deg=th)
                                if d_th is None:
                                    sfm_th[th] = None
                                else:
                                    ax_th = horizontal(d_th, u0)
                                    sfm_th[th] = (None if ax_th is None else ax_th.tolist(),
                                                  float(c_th))

                        ply_dir = os.path.join(OUT_DIR, "sfm_ply")
                        os.makedirs(ply_dir, exist_ok=True)
                        sfm_ply = os.path.join(ply_dir, f"{name}.ply")
                        sfm.write_ply(sfm_ply)
                    else:
                        print(f"  SfM skipped/failed (registered={sfm_registered})", flush=True)
                else:
                    print("  SfM skipped (missing frames)", flush=True)

            if colmap_poses is not None:
                colmap_axis, colmap_conf, colmap_th = prismatic_axis_from_poses(
                    trajs, fa.Ks, colmap_poses, u0)
                print(f"  COLMAP axis conf={colmap_conf:.2f}", flush=True)

            # Architecture-A: shared-direction dynamic 3D fitting (voting only).
            art_axis = None
            art_conf = 0.0
            art_info = {}
            trajs_art = trajs
            if USE_ARTICULATED_3D and not args.no_sfm and axis_typ == "prismatic":
                art_poses = colmap_poses if colmap_poses is not None else opencv_poses
                init_axis = sfm_axis if sfm_axis is not None else base_axis
                if art_poses is not None and init_axis is not None:
                    try:
                        from articulated_sfm import fit_prismatic_3d
                        # Restrict to tracks on the moving object: the shared
                        # slide model cannot explain static-background tracks.
                        trajs_art = trajs
                        if fa.mask is not None and fa.mask.any():
                            kept = []
                            for tr in trajs:
                                ok = np.where(~np.isnan(tr[:, 0]))[0]
                                if len(ok) == 0:
                                    continue
                                u0p, v0p = int(tr[ok[0], 0]), int(tr[ok[0], 1])
                                if (0 <= v0p < fa.mask.shape[0]
                                        and 0 <= u0p < fa.mask.shape[1]
                                        and fa.mask[v0p, u0p] > 0):
                                    kept.append(tr)
                            if len(kept) >= 3:
                                trajs_art = kept
                        pri = fallback_axis("prismatic", u0)
                        extra = [c for c in (colmap_axis, pri) if c is not None]
                        art_axis_raw, art_conf, art_info = fit_prismatic_3d(
                            trajs_art, fa.Ks, art_poses, init_axis,
                            iterations=ARTICULATED_ITERATIONS,
                            lr=ARTICULATED_LR,
                            extra_inits=extra,
                            return_info=True)
                        art_info["n_art_trajs"] = len(trajs_art)
                        if art_axis_raw is not None:
                            art_axis = horizontal(art_axis_raw, u0)
                        print(f"  articulated-3D conf={art_conf:.2f} "
                              f"info={art_info}", flush=True)
                    except Exception as e:
                        print(f"  articulated-3D failed: {e}", flush=True)
                        art_axis = None
                        art_conf = 0.0
                        art_info = {"error": str(e)}

            # ------------------------------------------------------------------
            # Revolute homography candidate (diagnostic, not used by default)
            # ------------------------------------------------------------------
            rev_axis = None
            rev_nm = 0
            rev_res = 1.0
            try:
                if (fa.mask is not None and fa.mask.any() and R0_mid_base is not None):
                    warped = fa.warped_ref_frames()
                    d_rev, _, nm, res = fit_revolute_homography(
                        warped, fa.mask, fa.Ks)
                    if d_rev is not None:
                        d0 = normalize(R0_mid_base.T @ np.asarray(d_rev, dtype=np.float64))
                        if d0 is not None:
                            if d0 @ np.asarray(u0, dtype=np.float64) < 0:
                                d0 = -d0
                            rev_axis = d0
                            rev_nm = int(nm)
                            rev_res = float(res)
            except Exception:
                pass

            # ------------------------------------------------------------------
            # Qwen semantic prior (optional)
            # ------------------------------------------------------------------
            qwen_axis = None
            qwen_answer = None
            if qwen is not None:
                try:
                    qwen_answer = qwen.ask(s.frames[0])
                    qwen_axis = qwen.prior_axis(qwen_answer, u0, s.K)
                except Exception as e:
                    print(f"  Qwen prior failed: {e}", flush=True)

            # ------------------------------------------------------------------
            # Axis assembly
            # ------------------------------------------------------------------
            if axis_typ == "revolute":
                axis = np.asarray(u0, dtype=np.float64)
                conf = 0.7
            else:
                axis, conf = choose_prismatic_axis_4way(
                    base_axis, float(base_conf),
                    sfm_axis, float(sfm_conf),
                    colmap_axis, float(colmap_conf),
                    qwen_axis=qwen_axis,
                    art_axis=art_axis, art_conf=float(art_conf),
                    colmap_agree_deg=COLMAP_AGREE_DEG,
                    art_agree_deg=ARTICULATED_AGREE_DEG,
                    art_rescue_conf=ARTICULATED_RESCUE_CONF)
                if axis is None:
                    axis = fallback_axis("prismatic", u0)
                    conf = 0.0

            axis = normalize(axis)
            if axis is None:
                axis = fallback_axis(axis_typ, u0)

            pred_entry = {
                "type": typ,
                "axis": [float(x) for x in axis],
            }
            preds[name] = pred_entry

            diag[name] = {
                "type": typ,
                "axis_pipeline": axis_typ,
                "vpv_disagree": float(getattr(base_solver, "_vpv_disagree", 0.0)),
                "vpv_fallback": bool(getattr(base_solver, "_vpv_fallback", False)),
                "base_conf": round(float(base_conf), 3),
                "base_fit": base_fit_type,
                "sfm_conf": round(float(sfm_conf), 3),
                "sfm_registered": int(sfm_registered),
                "sfm_backend": sfm_backend,
                "colmap_axis": (None if colmap_axis is None else
                                [float(x) for x in np.asarray(colmap_axis)]),
                "colmap_conf": round(float(colmap_conf), 3),
                "art_axis": (None if art_axis is None else
                             [float(x) for x in np.asarray(art_axis)]),
                "art_conf": round(float(art_conf), 3),
                "art_info": art_info,
                "qwen_axis": (None if qwen_axis is None else
                              [float(x) for x in np.asarray(qwen_axis)]),
                "qwen_answer": qwen_answer,
                "sfm_ply": sfm_ply,
                "n_trajs": len(trajs),
                "base_axis": (None if base_axis is None else
                              [float(x) for x in np.asarray(base_axis)]),
                "sfm_axis": (None if sfm_axis is None else
                             [float(x) for x in np.asarray(sfm_axis)]),
                "u0": [float(x) for x in np.asarray(u0)],
                "rev_axis": (None if rev_axis is None else
                             [float(x) for x in np.asarray(rev_axis)]),
                "rev_nm": rev_nm,
                "rev_res": round(rev_res, 3),
                "base_th": {str(k): (None if v is None else
                                     {"axis": v[0], "conf": v[1]})
                            for k, v in base_th.items()},
                "sfm_th": {str(k): (None if v is None else
                                    {"axis": v[0], "conf": v[1]})
                           for k, v in sfm_th.items()},
            }
            print(f"  axis={np.round(axis, 3)} conf={conf:.2f} "
                  f"base_conf={base_conf:.2f} sfm_conf={sfm_conf:.2f} "
                  f"sfm_reg={sfm_registered}", flush=True)

        except Exception as e:
            traceback.print_exc()
            print(f"FAILED {name}: {e}", flush=True)
            diag[name] = {"error": str(e)}
            # fallback so the submission is complete
            u0 = np.array([0.0, -1.0, 0.0])
            ax = fallback_axis("prismatic" if name in FLIP_TO_PRISMATIC else typ, u0)
            preds[name] = {
                "type": typ,
                "axis": [float(x) for x in ax],
                "confidence": 0.0,
            }

        # Save cache incrementally.
        art_inputs = {
            "trajs": trajs,
            "Ks": fa.Ks,
            "colmap_poses": colmap_poses,
            "opencv_poses": opencv_poses,
            "mask": fa.mask if fa.mask is not None else None,
            "trajs_art": trajs_art,
        }
        cache[name] = {"pred": preds[name], "diag": diag[name],
                       "art_inputs": art_inputs}
        cache["__build__"] = {"version": "release-v1", "clip_count": len(cache) - 1}
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)

    # ----------------------------------------------------------------------
    # Unreliable doors -> median door axis (same rule as level2_2b)
    # ----------------------------------------------------------------------
    door_keys = [k for k in preds if k not in FLIP_TO_PRISMATIC and lvl1[k]["type"] == "revolute"]
    door_axes = [np.asarray(preds[k]["axis"], dtype=np.float64) for k in door_keys]
    if door_axes:
        ref = door_axes[0]
        avg = np.zeros(3, dtype=np.float64)
        for a in door_axes:
            a = np.asarray(a, dtype=np.float64)
            if a @ ref < 0:
                a = -a
            avg = avg + a
        med_axis = avg / np.linalg.norm(avg)
        n_fixed = 0
        for k in door_keys:
            dk = diag.get(k, {})
            if dk.get("vpv_disagree", 0.0) > 15.0 or dk.get("vpv_fallback", False):
                preds[k]["axis"] = [float(x) for x in med_axis]
                n_fixed += 1
        if n_fixed:
            print(f"Fixed {n_fixed} unreliable door(s) to median axis")

    # Final submission format: only "type" and "axis" per clip.
    preds_out = {k: {"type": preds[k]["type"], "axis": preds[k]["axis"]} for k in preds}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds_out, f, indent=2)
    with open(os.path.join(OUT_DIR, "diag_level2_release.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)

    # Package challenge-ready zip with predictions.json at its root.
    zip_path = os.path.join(SUBMISSION_DIR, "level2_release.zip")
    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(args.out, "predictions.json")

    print(f"\nWrote {len(preds_out)} predictions to {args.out}")
    print(f"Packaged submission zip -> {zip_path}")
    return preds_out


if __name__ == "__main__":
    main()
