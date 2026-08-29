"""End-to-end runner: Level 1 (Qwen3-VL) -> Level 2 (axis estimation).

Chains the two release folders so that the WHOLE challenge pipeline runs from
just this repository:

    level1_release/main.py            -> result/result_level1_qwen/predictions.json
    level2_release/build_predictions  -> reads that file (prefers it over the
                                         bundled assets fallback)
    level2_release/package + validate -> submissions/level2_release.zip

Usage
-----
    python run_pipeline.py                          # full chain
    python run_pipeline.py --dataset "D:\\...\\DATASET"
    python run_pipeline.py --mock                   # L1 with mock classifier (wiring test)
    python run_pipeline.py --level1-only           # stop after Level 1
    python run_pipeline.py --level2-only           # reuse existing L1 predictions
    python run_pipeline.py --no-sfm --no-colmap    # fast L2 baseline only

All other flags (--qwen, --no-refine, --max-clips, --verbose, --tilt, ...) are
forwarded to the corresponding stage.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CHALLENGE_ROOT = os.path.dirname(ROOT)
LEVEL1_DIR = os.path.join(CHALLENGE_ROOT, "level1_release")
LEVEL1_OUT = os.path.join(LEVEL1_DIR, "result", "result_level1_qwen",
                          "predictions.json")


def _resolve_dataset(dataset):
    if dataset:
        return dataset
    env = os.environ.get("HOI_DATASET_DIR", "")
    if env:
        return env
    return os.path.join(CHALLENGE_ROOT, "DATASET")


def _run(args):
    cmd = [sys.executable] + args
    print("\n" + "=" * 70)
    print(">> " + " ".join(cmd))
    print("=" * 70)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit(f"stage failed with exit code {rc}: {args[0]}")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="",
                    help="dataset root (default: HOI_DATASET_DIR or ../DATASET)")
    # stage selection
    ap.add_argument("--level1-only", action="store_true",
                    help="stop after Level 1 predictions")
    ap.add_argument("--level2-only", action="store_true",
                    help="skip Level 1; reuse existing Level 1 predictions")
    # level 1 options
    ap.add_argument("--mock", action="store_true",
                    help="Level 1: use mock classifier (no Qwen model)")
    ap.add_argument("--no-refine", action="store_true",
                    help="Level 1: disable geometric refinement")
    ap.add_argument("--max-clips", type=int, default=None,
                    help="Level 1: only process the first N clips")
    ap.add_argument("--strategy", default="ensemble",
                    choices=["ensemble", "cot", "forced"])
    ap.add_argument("--verbose", action="store_true")
    # level 2 options
    ap.add_argument("--qwen", action="store_true",
                    help="Level 2: enable Qwen3-VL semantic prior")
    ap.add_argument("--no-sfm", action="store_true",
                    help="Level 2: disable SfM (level2_2b baseline only)")
    ap.add_argument("--no-colmap", action="store_true",
                    help="Level 2: disable COLMAP backend")
    ap.add_argument("--tilt", type=float, default=None,
                    help="Level 2: door tilt factor (default 1.5)")
    args = ap.parse_args()

    dataset = _resolve_dataset(args.dataset)
    if not os.path.isdir(dataset):
        raise SystemExit(f"dataset dir not found: {dataset}")

    # ------------------------------------------------------------------
    # Stage 1: Level-1 classification
    # ------------------------------------------------------------------
    if not args.level2_only:
        l1_args = [os.path.join(LEVEL1_DIR, "main.py"),
                   "--dataset", dataset,
                   "--strategy", args.strategy]
        if args.mock:
            l1_args.append("--mock")
        if args.no_refine:
            l1_args.append("--no-refine")
        if args.max_clips is not None:
            l1_args += ["--max-clips", str(args.max_clips)]
        if args.verbose:
            l1_args.append("--verbose")
        _run(l1_args)
        if not os.path.exists(LEVEL1_OUT):
            raise SystemExit(
                f"Level 1 did not produce {LEVEL1_OUT}; aborting pipeline")

    if args.level1_only:
        print(f"\n[run_pipeline] Level 1 done: {LEVEL1_OUT}")
        return

    # If Level 1 already downloaded the MediaPipe hand model, share it with
    # Level 2 so it does not have to download a second copy.
    l1_task = os.path.join(LEVEL1_DIR, "models", "hand_landmarker.task")
    l2_task = os.path.join(ROOT, "models", "hand_landmarker.task")
    if os.path.exists(l1_task) and not os.path.exists(l2_task):
        try:
            os.makedirs(os.path.dirname(l2_task), exist_ok=True)
            with open(l1_task, "rb") as src, open(l2_task, "wb") as dst:
                dst.write(src.read())
            print(f"[run_pipeline] shared hand_landmarker.task "
                  f"level1_release -> level2_release")
        except OSError as e:
            print(f"[run_pipeline] could not share hand model: {e}")

    # ------------------------------------------------------------------
    # Stage 2: Level-2 axis estimation (reads the Level-1 result above)
    # ------------------------------------------------------------------
    l2_args = [os.path.join(ROOT, "build_predictions.py"),
               "--dataset", dataset]
    if args.qwen:
        l2_args.append("--qwen")
    if args.no_sfm:
        l2_args.append("--no-sfm")
    if args.no_colmap:
        l2_args.append("--no-colmap")
    if args.tilt is not None:
        l2_args += ["--tilt", str(args.tilt)]
    _run(l2_args)

    # ------------------------------------------------------------------
    # Stage 3: package + validate
    # ------------------------------------------------------------------
    _run([os.path.join(ROOT, "package.py")])
    _run([os.path.join(ROOT, "validate.py")])

    print("\n[run_pipeline] DONE. Submission zip: "
          "level2_release/submissions/level2_release.zip")
    print(f"  L1: {LEVEL1_OUT}")
    print(f"  L2: {os.path.join(ROOT, 'result', 'predictions.json')}")


if __name__ == "__main__":
    main()
