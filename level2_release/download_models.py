"""Automatic download of pretrained models for level2_release.

NO pretrained model is shipped inside this folder.  Run this script to fetch
what the pipeline needs:

    python download_models.py              # required: MediaPipe hand_landmarker.task
    python download_models.py --qwen       # optional: Qwen3-VL-4B-Instruct (~9 GB)

The hand landmarker is downloaded from Google's public MediaPipe model zoo
(requires internet).  The Qwen3-VL model is downloaded from Hugging Face
through ``huggingface_hub`` (requires ``pip install huggingface_hub`` and a
GPU with enough VRAM; it is only used by ``--qwen``).

If a file already exists and ``--force`` is not given, the download is skipped.
"""
import argparse
import os
import sys
import urllib.request

HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_EXPECTED_MIN_BYTES = 1_000_000  # the .task file is ~7 MB

QWEN_DEFAULT_REPO = "Qwen/Qwen3-VL-4B-Instruct"


def _here():
    return os.path.dirname(os.path.abspath(__file__))


def download_hand(models_dir, force=False):
    """Download the MediaPipe hand_landmarker.task (required for hand masks)."""
    os.makedirs(models_dir, exist_ok=True)
    dst = os.path.join(models_dir, "hand_landmarker.task")
    if os.path.exists(dst) and not force:
        size = os.path.getsize(dst)
        if size >= HAND_EXPECTED_MIN_BYTES:
            print(f"[download] hand_landmarker.task already present "
                  f"({size / 1e6:.1f} MB) - skipping")
            return dst
        print(f"[download] existing hand_landmarker.task is suspiciously small "
              f"({size} bytes), re-downloading")

    print(f"[download] fetching hand_landmarker.task from\n  {HAND_URL}")
    tmp = dst + ".part"
    try:
        req = urllib.request.Request(HAND_URL, headers={"User-Agent": "level2_release"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
        size = os.path.getsize(tmp)
        if size < HAND_EXPECTED_MIN_BYTES:
            raise RuntimeError(f"downloaded file too small ({size} bytes)")
        os.replace(tmp, dst)
        print(f"[download] saved hand_landmarker.task ({size / 1e6:.1f} MB) -> {dst}")
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return dst


def download_qwen(models_dir, repo, force=False, use_hf_transfer=False):
    """Download the Qwen3-VL model to ``models_dir/qwen3-vl-4b-instruct``.

    Requires the ``huggingface_hub`` package:
        pip install huggingface_hub
    """
    from huggingface_hub import snapshot_download  # noqa: F401 (import check)

    target = os.path.join(models_dir, "qwen3-vl-4b-instruct")
    os.makedirs(target, exist_ok=True)

    if any(f in os.listdir(target) for f in ("config.json", "model.safetensors.index.json")) \
            and not force:
        print(f"[download] Qwen model appears present in {target} - skipping")
        return target

    print(f"[download] downloading {repo} -> {target} "
          f"(this is large, ~9 GB, and may take a while)")
    snapshot_download(
        repo_id=repo,
        local_dir=target,
        local_dir_use_symlinks=False,
    )
    print(f"[download] Qwen3-VL model saved to {target}")
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir",
                    default=os.path.join(_here(), "models"))
    ap.add_argument("--qwen", action="store_true",
                    help="also download the optional Qwen3-VL model")
    ap.add_argument("--repo", default=QWEN_DEFAULT_REPO,
                    help="Hugging Face repo id for the Qwen3-VL model")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file exists")
    args = ap.parse_args()

    download_hand(args.models_dir, force=args.force)
    if args.qwen:
        try:
            download_qwen(args.models_dir, args.repo, force=args.force)
        except ImportError:
            print("[download] huggingface_hub is not installed.\n"
                  "        pip install huggingface_hub  (and torch, transformers)\n"
                  "        then re-run: python download_models.py --qwen")
            sys.exit(1)

    print("\nDone. Models live under:", os.path.abspath(args.models_dir))
    print("No pretrained model is bundled with this release; "
          "re-run this script on a new machine to fetch them.")


if __name__ == "__main__":
    main()
