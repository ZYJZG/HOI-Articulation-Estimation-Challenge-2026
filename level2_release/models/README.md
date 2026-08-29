# models/

This directory is intentionally **empty in the release**. Pretrained models are
downloaded on demand:

```bash
python download_models.py            # required: hand_landmarker.task (~7 MB)
python download_models.py --qwen     # optional: Qwen3-VL-4B-Instruct (~9 GB)
```

After downloading, it contains:

- `hand_landmarker.task` — MediaPipe hand landmark model, used by `hand.py`.
  Required for hand-mask quality; the pipeline degrades gracefully without it.
- `qwen3-vl-4b-instruct/` — Qwen3-VL model, used only when running with `--qwen`.
