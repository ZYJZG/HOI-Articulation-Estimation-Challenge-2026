"""Self-consistency diagnostics for level2_release.

No ground truth is available locally; these checks validate that the output
matches the expected structure: doors near the world-up direction, drawers
nearly horizontal.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    RESULT_DIR, LEVEL1_JSON, LEVEL1_FROM_LEVEL1_RELEASE,
)


def _default_level1():
    if os.path.exists(LEVEL1_FROM_LEVEL1_RELEASE):
        return LEVEL1_FROM_LEVEL1_RELEASE
    return LEVEL1_JSON


def ang(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b), -1.0, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level2", default=os.path.join(RESULT_DIR, "predictions.json"))
    ap.add_argument("--level1", default=_default_level1())
    args = ap.parse_args()

    with open(args.level1, encoding="utf-8") as f:
        lvl1 = json.load(f)
    with open(args.level2, encoding="utf-8") as f:
        lvl2 = json.load(f)

    up = np.array([0.0, -1.0, 0.0])
    doors, drawers = [], []
    for k in sorted(lvl2):
        t = lvl1[k]["type"]
        a = np.asarray(lvl2[k]["axis"], dtype=np.float64)
        a = a / np.linalg.norm(a)
        if t == "revolute":
            doors.append(ang(a, up))
        else:
            drawers.append(a)
    if doors:
        print(f"revolute: n={len(doors)} median angle from -y = {np.median(doors):.1f} deg "
              f"(p90={np.percentile(doors, 90):.1f})")
    if drawers:
        D = np.stack(drawers)
        horiz = np.abs(np.vstack([D[:, 0], D[:, 2]]).T).max(axis=1)
        print(f"prismatic: n={len(drawers)} median max(|x|,|z|) = {np.median(horiz):.2f} "
              f"(|y| p90 = {np.percentile(np.abs(D[:, 1]), 90):.2f})")
    return lvl2


if __name__ == "__main__":
    main()
