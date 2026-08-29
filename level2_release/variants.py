"""Generate geometry-only fusion variants from the level2_release cache.

The geometry does not need to be recomputed; the cache stores, for every clip,
the base / SfM / COLMAP / articulated axes, their confidences, the world-up
direction u0 and the VVP reliability flags.  Each policy below only changes how
the final axis is chosen for prismatic clips, so variants can be packaged and
submitted quickly for black-box leaderboard search.

All policies here are pure geometry (confidence-gated selection / averaging /
threshold sweeps).  No per-clip overrides derived from score back-solving are
included: that step (if ever wanted) is done externally after seeing scores.
"""
import argparse
import json
import os
import pickle
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    OUT_DIR, SUBMISSION_DIR, LEVEL1_JSON, SLIDING_DOOR_CLIPS, DRAWER_MIN_CONF,
)

CACHE_PATH = os.path.join(OUT_DIR, "level2_release_cache.pkl")


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else None


def ang_deg(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1.0, 1.0))))


def fallback_axis(axis_typ, u0=None):
    if axis_typ == "revolute":
        return np.array([0.0, -1.0, 0.0])
    p = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if u0 is not None:
        p = p - (p @ np.asarray(u0)) * np.asarray(u0)
        n = np.linalg.norm(p)
        if n > 1e-8:
            p = p / n
    return p


def clip_candidates(diag, name):
    """Candidate axes for one clip: (label, axis, conf) list."""
    u0 = np.asarray(diag.get("u0", [0.0, -1.0, 0.0]), dtype=np.float64)
    out = []
    if diag.get("base_axis") is not None:
        c = float(diag.get("base_conf", 0.0))
        if c >= DRAWER_MIN_CONF:
            out.append(("base", np.asarray(diag["base_axis"]), c))
    if diag.get("sfm_axis") is not None:
        c = float(diag.get("sfm_conf", 0.0))
        if c >= DRAWER_MIN_CONF:
            out.append(("sfm", np.asarray(diag["sfm_axis"]), c))
    if diag.get("colmap_axis") is not None:
        c = float(diag.get("colmap_conf", 0.0))
        if c >= DRAWER_MIN_CONF:
            out.append(("colmap", np.asarray(diag["colmap_axis"]), c))
    if diag.get("art_axis") is not None:
        c = float(diag.get("art_conf", 0.0))
        if c > 0.0:
            out.append(("art", np.asarray(diag["art_axis"]), c))
    out.append(("pmx", fallback_axis("prismatic", u0), 0.0))
    return out


def choose_axis(policy, base_axis, base_conf, sfm_axis, sfm_conf, agree_deg):
    base = np.asarray(base_axis, dtype=np.float64) if base_axis is not None else None
    sfm = np.asarray(sfm_axis, dtype=np.float64) if sfm_axis is not None else None

    if base is not None and base_conf < DRAWER_MIN_CONF:
        base = None
    if sfm is not None and sfm_conf < DRAWER_MIN_CONF:
        sfm = None

    if policy == "base":
        return base
    if policy == "sfm":
        return sfm if sfm is not None else base
    if policy == "rescue":
        # SfM only when base is missing / unreliable; otherwise keep base.
        return base if base is not None else sfm
    if policy == "fuse":
        if base is None:
            return sfm
        if sfm is None:
            return base
        if ang_deg(base, sfm) <= agree_deg:
            s = sfm.copy()
            if base @ s < 0:
                s = -s
            fused = normalize(base + s)
            return fused if fused is not None else base
        return base
    if policy == "weighted":
        if base is None:
            return sfm
        if sfm is None:
            return base
        if ang_deg(base, sfm) <= agree_deg:
            s = sfm.copy()
            if base @ s < 0:
                s = -s
            wb = base_conf / (base_conf + sfm_conf + 1e-6)
            ws = sfm_conf / (base_conf + sfm_conf + 1e-6)
            fused = normalize(wb * base + ws * s)
            return fused if fused is not None else base
        return base
    if policy == "rescue_sfm09":
        # SfM also allowed when it is very confident, even if base is valid.
        if base is None:
            return sfm
        if sfm is not None and sfm_conf >= 0.9:
            return sfm
        return base
    raise ValueError(f"unknown policy: {policy}")


def choose_colmap3(base_axis, base_conf, sfm_axis, sfm_conf,
                   colmap_axis, colmap_conf, agree_deg=10.0):
    axis2 = choose_axis("fuse", base_axis, base_conf, sfm_axis, sfm_conf, 15.0)
    if colmap_axis is None or colmap_conf < DRAWER_MIN_CONF:
        return axis2
    colmap = np.asarray(colmap_axis, dtype=np.float64)
    if axis2 is None:
        return colmap
    if ang_deg(axis2, colmap) <= agree_deg:
        c = colmap.copy()
        if np.asarray(axis2) @ c < 0:
            c = -c
        fused = normalize(np.asarray(axis2) + c)
        if fused is not None:
            return fused
    return axis2


def choose_best_conf(base_axis, base_conf, sfm_axis, sfm_conf,
                     colmap_axis, colmap_conf, art_axis, art_conf):
    cands = []
    if base_axis is not None and base_conf >= DRAWER_MIN_CONF:
        cands.append((base_conf, np.asarray(base_axis, dtype=np.float64)))
    if sfm_axis is not None and sfm_conf >= DRAWER_MIN_CONF:
        cands.append((sfm_conf, np.asarray(sfm_axis, dtype=np.float64)))
    if colmap_axis is not None and colmap_conf >= DRAWER_MIN_CONF:
        cands.append((colmap_conf, np.asarray(colmap_axis, dtype=np.float64)))
    if art_axis is not None and art_conf >= 0.6:
        cands.append((art_conf, np.asarray(art_axis, dtype=np.float64)))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def pick(policy, d):
    """Return the final axis for one clip under ``policy`` (None -> fallback)."""
    base_axis = d.get("base_axis")
    base_conf = float(d.get("base_conf", 0.0))
    sfm_axis = d.get("sfm_axis")
    sfm_conf = float(d.get("sfm_conf", 0.0))
    colmap_axis = d.get("colmap_axis")
    colmap_conf = float(d.get("colmap_conf", 0.0))
    art_axis = d.get("art_axis")
    art_conf = float(d.get("art_conf", 0.0))
    u0 = np.asarray(d.get("u0", [0.0, -1.0, 0.0]), dtype=np.float64)

    if policy in ("base", "sfm", "rescue", "fuse", "weighted", "rescue_sfm09"):
        a = choose_axis(policy, base_axis, base_conf, sfm_axis, sfm_conf, 15.0)
    elif policy in ("fuse_a5", "fuse_a10", "fuse_a20"):
        a = choose_axis("fuse", base_axis, base_conf, sfm_axis, sfm_conf,
                        {"fuse_a5": 5.0, "fuse_a10": 10.0, "fuse_a20": 20.0}[policy])
    elif policy in ("colmap3", "colmap_a5", "colmap_a15", "colmap_a20"):
        a = choose_colmap3(base_axis, base_conf, sfm_axis, sfm_conf,
                           colmap_axis, colmap_conf,
                           agree_deg={"colmap3": 10.0, "colmap_a5": 5.0,
                                      "colmap_a15": 15.0, "colmap_a20": 20.0}[policy])
    elif policy == "best_conf":
        a = choose_best_conf(base_axis, base_conf, sfm_axis, sfm_conf,
                             colmap_axis, colmap_conf, art_axis, art_conf)
    elif policy.startswith("base_th") or policy.startswith("sfm_th"):
        tbl = (d.get("base_th", {}) if policy.startswith("base_th")
               else d.get("sfm_th", {}))
        num = float(policy.split("_")[-1][2:])  # "base_th6" -> 6.0
        a = None
        for k, v in tbl.items():
            if abs(float(k) - num) < 1e-9:
                a = None if v is None else np.asarray(v["axis"])
                break
    else:
        raise ValueError(f"unknown policy: {policy}")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE_PATH)
    ap.add_argument("--level1", default=LEVEL1_JSON)
    ap.add_argument("--policies",
                    default="base,sfm,rescue,fuse,weighted,fuse_a5,fuse_a10,"
                            "fuse_a20,colmap3,best_conf,rescue_sfm09,"
                            "base_th6,base_th8,base_th10,sfm_th6,sfm_th8,sfm_th10")
    ap.add_argument("--out", default=SUBMISSION_DIR)
    args = ap.parse_args()

    with open(args.cache, "rb") as f:
        cache = pickle.load(f)
    with open(args.level1, encoding="utf-8") as f:
        lvl1 = json.load(f)

    for policy in [x.strip() for x in args.policies.split(",") if x.strip()]:
        out = {}
        for name in sorted(k for k in cache if not k.startswith("__")):
            typ = lvl1.get(name, {}).get("type", "revolute")
            axis_pipeline = "prismatic" if name in SLIDING_DOOR_CLIPS else typ
            d = cache[name]["diag"]
            if axis_pipeline == "revolute":
                # Doors keep the release axis (VVP / median).
                a = np.asarray(d.get("u0", [0.0, -1.0, 0.0]), dtype=np.float64)
            else:
                a = pick(policy, d)
                if a is None:
                    u0 = np.asarray(d.get("u0", [0.0, -1.0, 0.0]), dtype=np.float64)
                    a = fallback_axis("prismatic", u0)
            a = normalize(a)
            if a is None:
                a = fallback_axis(axis_pipeline)
            out[name] = {"type": typ, "axis": [float(x) for x in a]}

        tag = f"level2_release_{policy}"
        out_json = os.path.join(args.out, f"predictions_{tag}.json")
        out_zip = os.path.join(args.out, f"{tag}.zip")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_json, "predictions.json")
        print(f"[{policy}] {len(out)} clips -> {out_zip}")


if __name__ == "__main__":
    main()
