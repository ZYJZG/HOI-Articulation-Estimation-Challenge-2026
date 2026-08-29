"""Compare a Level-1 predictions.json against a reference submission.

Reference is normally the provided ground-truth-style submission archive
``level2_2c/submissions/s4.zip`` (a zip with predictions.json at its root).

Usage:
    python evaluate.py
    python evaluate.py --predictions path/to/predictions.json
    python evaluate.py --reference path/to/s4.zip

Only the ``type`` field is compared (Level 1 is joint-type classification).
Exit code 0 when accuracy == 1.0, 1 otherwise.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
_DEFAULT_PREDICTIONS = _PROJECT_DIR / "result" / "result_level1_qwen" / "predictions.json"
_DEFAULT_REFERENCE = _PROJECT_DIR / "reference" / "s4.zip"


def load_json(path: Path) -> dict:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.endswith("predictions.json")]
            if not names:
                raise ValueError(f"{path}: no predictions.json found in zip")
            return json.loads(zf.read(names[0]).decode("utf-8"))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=str, default=str(_DEFAULT_PREDICTIONS))
    parser.add_argument("--reference", type=str, default=str(_DEFAULT_REFERENCE))
    args = parser.parse_args()

    pred = load_json(Path(args.predictions))
    ref = load_json(Path(args.reference))

    clips = sorted(ref.keys())
    correct = 0
    mismatches = []
    for clip in clips:
        ptype = pred.get(clip, {}).get("type")
        rtype = ref[clip].get("type")
        if ptype == rtype:
            correct += 1
        else:
            mismatches.append((clip, ptype, rtype))

    total = len(clips)
    acc = correct / total if total else 0.0

    print(f"Reference : {args.reference}")
    print(f"Predictions: {args.predictions}")
    print(f"Accuracy  : {correct}/{total} = {acc:.3f}")
    if mismatches:
        print(f"\nMismatches ({len(mismatches)}):")
        for clip, p, r in sorted(mismatches):
            print(f"  {clip:22s} pred={p:10s} ref={r:10s}")
    else:
        print("All clips match the reference.")

    rev = sum(1 for c in clips if pred.get(c, {}).get("type") == "revolute")
    pri = sum(1 for c in clips if pred.get(c, {}).get("type") == "prismatic")
    print(f"Predicted distribution: revolute={rev}  prismatic={pri}")

    return 0 if acc == 1.0 else 1


if __name__ == "__main__":
    sys.exit(main())
