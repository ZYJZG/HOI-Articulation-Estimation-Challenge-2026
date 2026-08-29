"""pycolmap/COLMAP backend (from level2_2c.colmap_backend).

Runs a complete incremental SfM pipeline on the sampled frames of one clip and
returns camera poses in the frame-0 camera coordinate system:

    X_cam = R @ X_frame0 + t

Only the rotations are used by the downstream axis estimator; translations are
kept for diagnostics.  Every function degrades gracefully: if pycolmap is not
installed, or any part of the COLMAP pipeline fails, the caller falls back to
the OpenCV ``StaticSfM`` backend.
"""
import os

import cv2
import numpy as np


def _resize_for_colmap(rgb, max_dim=1600, image_scale=None):
    h, w = rgb.shape[:2]
    if image_scale is not None:
        scale = float(image_scale)
        if scale >= 1.0:
            return rgb, 1.0
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA), scale
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return rgb, scale
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA), scale


def _rigid_matrix(cam_from_world):
    """Return the 4x4 numpy array of a pycolmap Rigid3d object."""
    for attr in ("matrix", "to_array"):
        if hasattr(cam_from_world, attr):
            m = getattr(cam_from_world, attr)
            if callable(m):
                m = m()
            if m is None:
                continue
            arr = np.asarray(m, dtype=np.float64)
            if arr.size == 12:
                arr = arr.reshape(3, 4)
                M = np.eye(4)
                M[:3, :] = arr
                return M
            if arr.size == 16:
                return arr.reshape(4, 4)
            return None
    # Fallback: quaternion + translation.
    rot = cam_from_world.rotation
    if callable(rot):
        rot = rot()
    q = np.asarray([rot.w, rot.x, rot.y, rot.z], dtype=np.float64)
    t = cam_from_world.translation
    if callable(t):
        t = t()
    t = np.asarray(t, dtype=np.float64)
    R = _quat_to_rot(q)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def _quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _extract_features(database_path, image_dir, camera_params_str):
    import pycolmap

    attempts = []
    # Preferred call: known intrinsics.
    attempts.append(lambda: pycolmap.extract_features(
        database_path, image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model="SIMPLE_PINHOLE",
        camera_params=camera_params_str))
    # Some versions use an options object / positional API.
    attempts.append(lambda: pycolmap.extract_features(
        database_path, image_dir,
        pycolmap.CameraMode.SINGLE, "SIMPLE_PINHOLE", camera_params_str))
    attempts.append(lambda: pycolmap.extract_features(database_path, image_dir))

    last_exc = None
    for fn in attempts:
        try:
            if os.path.exists(database_path):
                os.remove(database_path)
            fn()
            return True
        except Exception as e:  # noqa: BLE001
            last_exc = e
    if last_exc is not None:
        print(f"[colmap] extract_features failed: {last_exc}")
    return False


def _match_and_map(database_path, image_dir, output_path):
    import pycolmap

    try:
        pycolmap.match_exhaustive(database_path)
    except Exception as e:  # noqa: BLE001
        print(f"[colmap] match_exhaustive failed: {e}")
        return None

    maps = None
    attempts = [
        lambda: pycolmap.incremental_mapping(database_path, image_dir, output_path),
        lambda: pycolmap.incremental_mapping(database_path, image_dir),
    ]
    for fn in attempts:
        try:
            maps = fn()
            if maps:
                break
        except Exception as e:  # noqa: BLE001
            print(f"[colmap] incremental_mapping failed: {e}")
            maps = None
    return maps


def run_colmap_poses(seq, idx, K, work_dir, max_dim=1600,
                     image_scale=None, min_registered_frames=8,
                     use_cache=True):
    """Run COLMAP and return poses aligned to frame 0.

    Returns a list of ``(R, t)`` (or None for unregistered frames) if
    successful, otherwise None.  Successful pose lists are cached on disk
    (``poses_<max_dim>.npz``) because the COLMAP pipeline is deterministic and
    by far the most expensive part of the build.
    """
    try:
        import pycolmap  # noqa: F401
    except Exception:
        return None

    os.makedirs(work_dir, exist_ok=True)
    scale_key = f"{image_scale:.4f}" if image_scale is not None else "none"
    cache_path = os.path.join(work_dir, f"poses_{int(max_dim)}_{scale_key}.npz")

    if use_cache and os.path.exists(cache_path):
        try:
            z = np.load(cache_path, allow_pickle=False)
            R = z["R"]
            t = z["t"]
            mask = z["mask"]
            if R.shape[0] == len(idx) and t.shape[0] == len(idx) and mask.shape[0] == len(idx):
                poses = []
                for k in range(len(idx)):
                    if mask[k]:
                        poses.append((R[k], t[k]))
                    else:
                        poses.append(None)
                return poses
        except Exception:
            pass

    try:
        os.makedirs(work_dir, exist_ok=True)
        image_dir = os.path.join(work_dir, "images")
        sparse_dir = os.path.join(work_dir, "sparse")
        database_path = os.path.join(work_dir, "database.db")
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(sparse_dir, exist_ok=True)

        # Export sampled frames at a bounded resolution.
        first_img = seq.read(idx[0])
        first_img, scale = _resize_for_colmap(first_img, max_dim=max_dim,
                                              image_scale=image_scale)
        Ks = K.copy()
        Ks[:2] *= scale

        frame_names = []
        for k, i in enumerate(idx):
            rgb = seq.read(i)
            rgb, _ = _resize_for_colmap(rgb, max_dim=max_dim,
                                        image_scale=image_scale)
            name = f"frame_{k:05d}.jpg"
            path = os.path.join(image_dir, name)
            cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frame_names.append(name)

        camera_params_str = f"{Ks[0, 0]},{Ks[1, 1]},{Ks[0, 2]},{Ks[1, 2]}"
        if not _extract_features(database_path, image_dir, camera_params_str):
            return None

        maps = _match_and_map(database_path, image_dir, sparse_dir)
        if not maps:
            return None

        # Pick the largest reconstruction.  pycolmap may return a dict
        # (reconstruction_id -> Reconstruction) or a list of reconstructions.
        def _num_reg(r):
            v = getattr(r, "num_reg_images", 0)
            return v() if callable(v) else int(v)

        if isinstance(maps, dict):
            rec = max(maps.values(), key=_num_reg)
        elif hasattr(maps, "images"):
            rec = maps
        else:
            rec = max(maps, key=_num_reg)

        def _img_name(img):
            n = getattr(img, "name", None)
            if callable(n):
                n = n()
            return str(n)

        image_map = {_img_name(img): img for img in rec.images.values()}

        poses = [None] * len(idx)
        for k, name in enumerate(frame_names):
            img = image_map.get(name)
            if img is None:
                continue
            c2w = img.cam_from_world
            if callable(c2w):
                c2w = c2w()
            M = _rigid_matrix(c2w)
            if M is None:
                continue
            poses[k] = (M[:3, :3], M[:3, 3])

        registered = [p for p in poses if p is not None]
        if len(registered) < min_registered_frames or poses[0] is None:
            return None

        # Align world to the frame-0 camera coordinate system.
        R0, t0 = poses[0]
        R0 = np.asarray(R0, dtype=np.float64).reshape(3, 3)
        t0 = np.asarray(t0, dtype=np.float64).reshape(3)
        for k in range(len(poses)):
            if poses[k] is None:
                continue
            Rk, tk = poses[k]
            Rk = np.asarray(Rk, dtype=np.float64).reshape(3, 3)
            tk = np.asarray(tk, dtype=np.float64).reshape(3)
            R_new = Rk @ R0.T
            t_new = tk - R_new @ t0
            poses[k] = (R_new, t_new)

        # Persist for the next build.
        try:
            R_all = np.zeros((len(idx), 3, 3), dtype=np.float64)
            t_all = np.zeros((len(idx), 3), dtype=np.float64)
            mask = np.zeros(len(idx), dtype=np.uint8)
            for k in range(len(idx)):
                if poses[k] is not None:
                    R_all[k] = poses[k][0]
                    t_all[k] = poses[k][1]
                    mask[k] = 1
            np.savez(cache_path, R=R_all, t=t_all, mask=mask)
        except Exception:
            pass

        return poses
    except Exception as e:  # noqa: BLE001
        print(f"[colmap] pipeline failed for {seq.name}: {e}")
        return None
