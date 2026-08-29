# Level 1 — Joint-Type Classification (revolute / prismatic)

This folder is the release version of the final Level-1 pipeline. **No model
weights are bundled in the repository** — if a model is not found locally at
runtime it is downloaded automatically (Qwen3-VL weights from Hugging Face; the
MediaPipe `hand_landmarker.task` from a Hugging Face mirror with the Google
MediaPipe model library as fallback).

## Layout

```
level1_release/
├── main.py               # entry point: Qwen3-VL ensemble + geometric refinement
├── qwen_classifier.py    # Qwen3-VL-4B loading / ensemble / structure-prompt parsing
├── geometric_refine.py   # geometric refinement (wrist straightness + KLT diversity + structure)
├── model_utils.py        # automatic model download (Hugging Face / Google fallback)
├── prompts.py            # three prompts (CoT / forced choice / structure)
├── hand_utils.py         # MediaPipe hand landmarks + wrist straightness
├── raft_flow.py          # RAFT-Large optical flow
├── flow_viz.py           # flow visualisation + statistics
├── frame_sampler.py      # frame sampling
├── trajectory_viz.py     # point-trajectory visualisation
├── evaluate.py           # accuracy vs. the reference submission
├── run_gpu.ps1 / .bat    # run on GPU with the blackwelltorch310 environment
├── requirements.txt
├── .gitignore
├── README.md             # Chinese README
├── README_EN.md          # this file
├── README_REFINE.md      # method details and verification notes
├── models/               # hand_landmarker.task downloaded at runtime (not tracked)
└── reference/
    └── s4.zip            # evaluation reference (predictions.json at root)
```

## Model auto-download

| Model | Source | Notes |
|---|---|---|
| Qwen3-VL-4B-Instruct | Hugging Face `Qwen/Qwen3-VL-4B-Instruct` | used when a local `qwen3-vl-4b-instruct/` exists; otherwise `transformers` downloads it to the cache |
| MediaPipe hand_landmarker.task | Hugging Face mirror (community `ALock/hand_gesture`) → Google model library fallback | used when `models/hand_landmarker.task` exists locally; otherwise downloaded automatically |

To force the Hugging Face mirror (e.g. in mainland China), set:

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## Environment

- Anaconda environment `blackwelltorch310` (PyTorch 2.7 + CUDA, RTX 5070 Ti).
- Key dependencies: `torch`, `transformers`, `huggingface_hub`, `torchvision`,
  `opencv-python`, `mediapipe`, `numpy` (see `requirements.txt`).

## Running

The dataset is given with `--dataset` (a root directory containing
`kitchen_9_objX/` / `kitchen_16_objX/` subfolders, each with an `rgb/`
directory).

```powershell
cd level1_release

# GPU inference (default: deterministic greedy decoding, temperature=0;
# reproducible; missing models are downloaded automatically)
.\run_gpu.ps1 --dataset "D:\...\DATASET"
# or explicitly
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" main.py --dataset "D:\...\DATASET" --strategy ensemble --device cuda

# compare with the reference and print accuracy
& "C:\ProgramData\anaconda3\envs\blackwelltorch310\python.exe" evaluate.py
```

Output is written to `result/result_level1_qwen/predictions.json`.

## End-to-end wiring with level2_release

Level-1 contract: `result/result_level1_qwen/predictions.json` (format
`{"<clip>": {"type": "revolute|prismatic", "confidence": ...}}`).

`level2_release/build_predictions.py` prefers this file as the Level-1 type
source (falling back to its bundled `assets/level1_corrected.json`). Full chain:

```bash
# from the workspace root (only level1_release and level2_release are needed)
python level2_release/run_pipeline.py --dataset "D:\...\DATASET"
# staged
python level2_release/run_pipeline.py --level1-only    # Level 1 only
python level2_release/run_pipeline.py --level2-only    # reuse existing L1 results
```

## Common arguments

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `./DATASET` | dataset root |
| `--strategy` | `ensemble` | `ensemble` / `cot` / `forced` |
| `--device` | `cuda` (if available) | inference device |
| `--temperature` | `0.0` | 0 = deterministic greedy decoding |
| `--no-refine` | off | disable the geometric refinement |
| `--mock` | off | use a mock classifier (no real model) |
| `--max-clips` | none | process only the first N clips |
| `--verbose` | off | per-clip logging |

## Results

The Qwen3-VL two-prompt ensemble tends to misclassify some sliding furniture as
doors (revolute). `geometric_refine.py` provides two **general, one-way**
physical checks — wrist-trajectory straightness and structure evidence
(appearance judgment on a START/END ROI crop, gated by KLT direction
diversity) — which only ever flip revolute → prismatic and therefore cannot
introduce new door errors. With this refinement, the output matches the bundled
reference submission exactly on the official 40 clips: accuracy **1.0 (40/40)**.
See `README_REFINE.md` for details.

## Compliance

The solution uses only the challenge-provided data (RGB frames and intrinsics),
no external data and no manual annotation of the test set; all experiments and
submissions were conducted in full compliance with the competition rules.
