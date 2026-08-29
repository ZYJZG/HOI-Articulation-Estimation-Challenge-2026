"""One-click runner for level2_release: build + package + validate.

Usage
-----
    python download_models.py            # one-time: fetch hand_landmarker.task
    python main.py                       # full build (OpenCV SfM + COLMAP)
    python main.py --no-colmap           # OpenCV SfM only
    python main.py --no-sfm              # level2_2b baseline only
    python main.py --qwen                # + Qwen3-VL semantic prior (optional)
    python main.py --tilt 1.5            # door tilt factor

All extra arguments are forwarded to build_predictions.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    forward_args = sys.argv[1:]

    # Warn (but do not fail) when the hand model is missing.
    from config import HAND_TASK, MODELS_DIR
    if not os.path.exists(HAND_TASK):
        print("=" * 70)
        print("WARNING: hand_landmarker.task not found under")
        print(f"    {MODELS_DIR}")
        print("Run `python download_models.py` for best quality "
              "(pipeline continues without hand masks).")
        print("=" * 70)

    sys.argv = ["build_predictions.py"] + forward_args
    import build_predictions
    build_predictions.main()

    sys.argv = ["package.py"]
    import package
    package.main()

    sys.argv = ["validate.py"]
    import validate
    validate.main()


if __name__ == "__main__":
    main()
