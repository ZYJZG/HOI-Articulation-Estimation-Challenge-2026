"""Model auto-download helpers.

No model weights are bundled in this repository.  At run time, when a model is
not found locally it is downloaded automatically:

  * Qwen3-VL-4B-Instruct  -> Hugging Face  (``Qwen/Qwen3-VL-4B-Instruct``)
  * MediaPipe hand landmarker (``hand_landmarker.task``)
                          -> Hugging Face first, then the official Google
                             MediaPipe model registry as a fallback.

To use a Hugging Face mirror (e.g. for users in China) set the ``HF_ENDPOINT``
environment variable, e.g. ``https://hf-mirror.com``.  ``huggingface_hub`` and
``transformers`` respect it automatically.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

QWEN_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_LOCAL_DIR_NAME = "qwen3-vl-4b-instruct"

HAND_LANDMARKER_FILENAME = "hand_landmarker.task"
# Community mirror of MediaPipe's hand_landmarker.task on the Hub.  Kept as a
# module constant so it is trivial to point at another repo if needed.
HAND_LANDMARKER_HF_REPO = "ALock/hand_gesture"
HAND_LANDMARKER_HF_REPO_TYPE = "space"
# Canonical Google MediaPipe model registry (used as fallback).
HAND_LANDMARKER_GOOGLE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def resolve_qwen_model_dir(release_dir: Path) -> str:
    """Return the local Qwen dir if present, otherwise the HF model id.

    ``transformers.from_pretrained`` will then download the model from the Hub
    into its cache automatically.
    """
    local = release_dir / QWEN_LOCAL_DIR_NAME
    if local.is_dir() and any(local.iterdir()):
        return str(local)
    print(f"[Qwen3VL] Local model not found -> will download '{QWEN_MODEL_ID}' "
          "from Hugging Face.")
    return QWEN_MODEL_ID


def ensure_hand_landmarker_task(models_dir: Path) -> str:
    """Return the path to hand_landmarker.task, downloading it if missing.

    Tries the Hugging Face mirror first, then falls back to the official
    Google MediaPipe registry.
    """
    local = models_dir / HAND_LANDMARKER_FILENAME
    if local.exists():
        return str(local)

    models_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hugging Face
    try:
        from huggingface_hub import hf_hub_download
        print(f"[MediaPipe] Downloading {HAND_LANDMARKER_FILENAME} from "
              f"Hugging Face ({HAND_LANDMARKER_HF_REPO}) ...")
        hf_hub_download(
            repo_id=HAND_LANDMARKER_HF_REPO,
            filename=HAND_LANDMARKER_FILENAME,
            repo_type=HAND_LANDMARKER_HF_REPO_TYPE,
            local_dir=str(models_dir),
        )
        if local.exists():
            return str(local)
    except Exception as e:  # noqa: BLE001
        print(f"[MediaPipe] Hugging Face download failed ({e}); falling back ...")

    # 2) official Google MediaPipe registry
    print(f"[MediaPipe] Downloading from official MediaPipe registry ...")
    tmp = models_dir / (HAND_LANDMARKER_FILENAME + ".part")
    urllib.request.urlretrieve(HAND_LANDMARKER_GOOGLE_URL, str(tmp))
    tmp.rename(local)
    return str(local)
