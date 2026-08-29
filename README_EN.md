# HOI Articulation Estimation Challenge 2026 — 🥇 1st-Place Solution

[![Leaderboard](https://img.shields.io/badge/Leaderboard-🥇%201st%20Place-gold)](https://www.codabench.org/competitions/17342/)
[![L1 Type Accuracy](https://img.shields.io/badge/L1%20Type%20Accuracy-1.00%20(40%2F40)-brightgreen)](https://www.codabench.org/competitions/17342/)
[![L2 Mean Error](https://img.shields.io/badge/L2%20Axis%20Error%20mean-31.39%C2%B0-blue)](https://www.codabench.org/competitions/17342/)
[![L2 Median Error](https://img.shields.io/badge/L2%20Axis%20Error%20median-25.05%C2%B0-blue)](https://www.codabench.org/competitions/17342/)

> Open-source code of the **1st-place solution** (participant ID: `zyjzg`) to the
> [**HOI Articulation Estimation Challenge**](https://www.codabench.org/competitions/17342/),
> the official competition of the **ECCV 2026 Workshop on Force-Grounded,
> Cross-View Articulated Manipulation**.

中文版：[README.md](README.md) · Sub-folder docs: [level1_release/README_EN.md](level1_release/README_EN.md) · [level2_release/README_EN.md](level2_release/README_EN.md)

## Leaderboard

Ranking rule: lexicographic order of **L1 Type Accuracy (higher is better) →
L2 Axis Angle Error mean (lower is better) → L2 Axis Angle Error median (lower
is better)**, in decreasing priority.

| # | Participant | L1 Type Accuracy | L2 Axis Angle Error mean (°) | L2 Axis Angle Error median (°) |
|---|---|---|---|---|
| 🥇 | **zyjzg (this repository)** | **1.0** | **31.39** | 25.05 |
| 🥈 | qrmxt | 1.0 | 33.47 | 24.29 |
| 🥉 | HingeSight | 1.0 | 62.25 | 64.27 |
| 4 | rafay | 0.93 | 31.97 | 27.07 |
| 5 | yancy | 0.72 | 51.54 | 54.44 |
| 6 | DA3-Streaming + ArtiPoint (Uni Freiburg) | 0.53 | 53.78 | 55.51 |
| 7 | ATeam | 0.53 | 57.91 | 70.7 |
| 8 | icebear | 0.35 | 65.53 | 71.07 |

> Tied with the runner-up on L1 accuracy (1.0), our solution wins on the
> **lower L2 mean error (31.39° < 33.47°)**; although the runner-up has a
> slightly lower median (24.29°), the ranking prioritises mean over median.

## About the challenge

**Task**: given short egocentric RGB clips of a human hand interacting with
kitchen furniture, predict the articulation model for each clip — one
submission is scored at two difficulty levels:

- **Level 1 — Type**: classify the joint as `revolute` or `prismatic`;
- **Level 2 — Axis**: estimate the joint **axis**, a 3-D unit direction vector
  in the first RGB camera frame;
- **position** *(optional)*: a 3-D point on the axis (metres, same frame); not
  used in the primary ranking.

**Data**: the official split contains **40 object interactions** from
`kitchen_9` and `kitchen_16` (e.g. `kitchen_9_obj1`, `kitchen_16_obj7`). One
folder per clip with `rgb/` (JPEG frames, filename = timestamp in
nanoseconds) and `intrinsics.json` (camera intrinsics).

**Coordinate convention**: all axes and positions are expressed in the **first
RGB camera frame** (OpenCV: x-right, y-down, z-forward; metres).

**Evaluation**:

- Level 1: type accuracy — fraction of correct `revolute` / `prismatic`
  predictions (higher is better);
- Level 2: sign-invariant axis angle error in degrees,
  `angle_error = arccos(|dot(normalize(pred), normalize(gt))|)` — `d` and `-d`
  are the same physical axis; reported as **mean (primary)** and **median**
  (lower is better).

**Submission format**: a zip archive containing `predictions.json` at its
root:

```json
{
  "kitchen_9_obj1":  {"type": "revolute",  "axis": [0.0, 1.0, 0.0]},
  "kitchen_16_obj7": {"type": "prismatic", "axis": [1.0, 0.0, 0.0]}
}
```

**Timeline**: opens 2026-07-01 · deadline 2026-08-21 · results announced
2026-09-01. The competition attracted 26 participants and 158 submissions.

**Rules highlights**: data may be used only for research and challenge
participation; pretrained models and external public resources are permitted
unless prohibited (must be disclosed in the submission description); automated
probing of the hidden test set and excessive leaderboard probing are banned;
top teams must provide a short technical report; winners are invited to
present at the ECCV 2026 Workshop.

## Method overview

The solution consists of two self-contained release folders, reproducible end
to end:

### Level 1 — Qwen3-VL ensemble + geometric refinement (`level1_release/`)

- **Qwen3-VL-4B-Instruct dual-prompt ensemble** (chain-of-thought / forced
  choice) with deterministic greedy decoding (`temperature=0`), fully
  reproducible;
- **Geometric refinement**: two **general, one-way** physical checks —
  wrist-trajectory straightness and structure evidence (START/END ROI
  appearance gated by KLT direction diversity) — which only ever flip
  `revolute` → `prismatic` and cannot introduce new door errors;
- Accuracy **1.0 (40/40)** on the official 40 clips.

### Level 2 — Static-background SfM + multi-way geometric fusion (`level2_release/`)

Core assumption: **the egocentric camera moves, but the kitchen background is
static** — static-background SfM recovers the camera poses, replacing the
drifting frame-to-frame ORB rotation chain of earlier solutions.

1. MediaPipe hand mask → two-pass ORB rotation chain → residual-flow motion
   mask → KLT trajectories;
2. **Drawer (prismatic) axis**: rotation-corrected KLT rays → PCA / RANSAC
   robust fitting → rotated into frame 0 → forced horizontal;
3. **Static-background SfM, two backends**: OpenCV `StaticSfM` and
   pycolmap/COLMAP each reconstruct camera poses in frame 0, yielding
   independent SfM axis estimates;
4. **Architecture-A**: shared-sliding-direction model `X_p + s_k·d` fitted on
   the moving-part trajectories, used as a voter only;
5. **4-way conservative fusion** (base / SfM / COLMAP / art) arbitrated by
   angular agreement + confidence (agree → average; strong base vs.
   disagreement → keep base; weak base → SfM rescue; all weak → ±x or Qwen
   prior);
6. **Door (revolute) axis**: world-up direction u0 from the vertical vanishing
   point (VVP); unreliable doors are replaced by the median door axis;
7. Per-clip incremental cache → `predictions.json` + packaged submission zip.

The release is a **pure-geometry pipeline**: no per-clip hard-coded axes and
no leaderboard-driven per-clip tuning; the only empirical prior is
`config.SLIDING_DOOR_CLIPS`, which routes five clips with measured horizontal
axes through the prismatic pipeline (a type-level correction).

## Repository layout

```
HOI-Articulation-Estimation-Challenge-2026/
├── level1_release/          # Final Level 1 release: Qwen3-VL ensemble + geometric refinement
│   ├── main.py              #   entry point
│   ├── qwen_classifier.py   #   Qwen3-VL loading / ensemble / prompt parsing
│   ├── geometric_refine.py  #   geometric refinement
│   ├── evaluate.py          #   accuracy vs. the reference submission
│   └── README_EN.md         #   detailed documentation (Chinese: README.md)
│
└── level2_release/          # Final Level 2 release: static-background SfM + multi-way fusion
    ├── build_predictions.py #   main pipeline (orchestration / fusion / cache / output)
    ├── run_pipeline.py      #   end-to-end: L1 → L2 → package → validate
    ├── sfm.py / colmap_backend.py   # OpenCV SfM / COLMAP backends
    ├── axis.py / axis_robust.py     # axis fitting (PCA / RANSAC / IRLS)
    ├── package.py / validate.py     # submission zip packaging / self-consistency checks
    └── README_EN.md         #   detailed documentation (Chinese: README.md)
```

**No model weights are bundled.** Qwen3-VL and the MediaPipe
`hand_landmarker.task` are downloaded automatically on first run (Hugging Face
first, Google model library as fallback; set
`HF_ENDPOINT=https://hf-mirror.com` for a mirror).

## Quick start

```bash
# 1. Install dependencies (a conda env with PyTorch + CUDA is recommended)
pip install -r level1_release/requirements.txt
pip install -r level2_release/requirements.txt

# 2. Pre-download models (required: MediaPipe hand_landmarker ~7 MB;
#    optional: Qwen3-VL-4B ~9 GB)
python level2_release/download_models.py
python level2_release/download_models.py --qwen     # optional

# 3. End-to-end: L1 types → L2 axes → package → validate
python level2_release/run_pipeline.py --dataset /path/to/DATASET

# Staged runs
python level2_release/run_pipeline.py --level1-only   # Level 1 only
python level2_release/run_pipeline.py --level2-only   # reuse existing L1 results
```

- The dataset root must contain `kitchen_9_objX/` / `kitchen_16_objX/` (each
  with `rgb/` and `intrinsics.json`); the `HOI_DATASET_DIR` environment
  variable can also be used.
- L1 contract: `level1_release/result/result_level1_qwen/predictions.json`.
  Level 2 prefers this file and falls back to the bundled
  `assets/level1_corrected.json`, so each folder also runs independently.

## Outputs

| File | Description |
|---|---|
| `level2_release/result/predictions.json` | per clip `{"type": ..., "axis": [x, y, z]}` (unit vector, frame-0 camera frame) |
| `level2_release/submissions/level2_release.zip` | challenge submission format (type + axis) |
| `level2_release/out/diag_level2_release.json` | per-clip diagnostics (per-branch axes and confidences, u0, VVP reliability) |
| `level2_release/out/sfm_ply/*.ply` | static-background sparse point clouds |

## Open-source scope

The final leaderboard results were obtained by applying a further refinement
on top of the released core pipeline. Because the dataset is dominated by
kitchen scenes, all captured from a first-person, camera-forward viewpoint,
this specific setting can cause a finely tuned model to overfit to background
and motion patterns. To avoid misleading users of this repository and to
ensure good generalization to other scenes, we open-source the **core
pipeline** (all of Level 1 and the main Level-2 pipeline) and keep the final
fine-tuning step closed.

## Compliance

The solution uses only the challenge-provided data (RGB frames and
intrinsics), no external data and no manual annotation of the test set; all
experiments and submissions were conducted in full compliance with the
[competition rules](https://www.codabench.org/competitions/17342/).

## Links

- Competition page: <https://www.codabench.org/competitions/17342/>
- Data download: <https://drive.google.com/drive/folders/1ComztQORvvmHgPpnxQJ95pAp5All7yBP?usp=drive_link>
- Level 1 details: [level1_release/README_EN.md](level1_release/README_EN.md) ([中文](level1_release/README.md))
- Level 2 details: [level2_release/README_EN.md](level2_release/README_EN.md) ([中文](level2_release/README.md))
