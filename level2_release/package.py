"""Package level2_release predictions into a challenge-ready zip.

Merges the level-1 types with the level-2 axes, writing only
``{"type", "axis"}`` per clip.  The level-1 source follows the same preference
as build_predictions: the live ``level1_release`` output when present, else
``assets/level1_corrected.json``.
"""
import argparse
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (  # noqa: E402
    RESULT_DIR, SUBMISSION_DIR, LEVEL1_JSON, LEVEL1_FROM_LEVEL1_RELEASE,
)


def _default_level1():
    if os.path.exists(LEVEL1_FROM_LEVEL1_RELEASE):
        return LEVEL1_FROM_LEVEL1_RELEASE
    return LEVEL1_JSON


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level2", default=os.path.join(RESULT_DIR, "predictions.json"))
    ap.add_argument("--out", default=os.path.join(SUBMISSION_DIR, "level2_release.zip"))
    ap.add_argument("--level1", default=_default_level1())
    args = ap.parse_args()

    with open(args.level1, encoding="utf-8") as f:
        lvl1 = json.load(f)
    with open(args.level2, encoding="utf-8") as f:
        lvl2 = json.load(f)

    merged = {}
    for k in lvl1:
        if k not in lvl2:
            print(f"warning: missing axis for {k}, using fallback")
            merged[k] = {"type": lvl1[k]["type"], "axis": [0.0, -1.0, 0.0]}
        else:
            merged[k] = {
                "type": lvl1[k]["type"],
                "axis": lvl2[k]["axis"],
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = os.path.join(os.path.dirname(args.out), "predictions_level2_release.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tmp, "predictions.json")
    print(f"wrote {len(merged)} clips -> {args.out}")


if __name__ == "__main__":
    main()
