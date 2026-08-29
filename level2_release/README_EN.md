# level2_release — Final Level 2 Joint-Axis Estimation (self-contained release)

This folder is the self-contained release of the **final Level 2 solution** for
the HOI Articulation Estimation Challenge: it merges the validated geometry
stack and the final pipeline into one independently runnable folder that keeps
only the **pure-geometry flow**.

> The release contains only the core geometry pipeline — no per-clip hard-coded
> axes and no per-clip adjustments driven by leaderboard feedback. The only
> empirical prior is `config.SLIDING_DOOR_CLIPS`, which routes five clips with
> measured horizontal axes through the prismatic pipeline (a type-level
> correction).

## Method overview

Core assumption: **the (egocentric) camera moves, but the kitchen background is
static** — static-background SfM/COLMAP recovers the camera poses, replacing
the drifting frame-to-frame ORB rotation chain of earlier solutions.

Per-clip pipeline (`build_predictions.py`):

1. **L1 type**: read from `assets/level1_corrected.json` (corrected type
   labels);
2. **Baseline geometry**: MediaPipe hand mask → ORB frame-to-frame rotation
   chain (two-pass) → residual-flow motion mask → KLT trajectories; SIFT +
   essential matrix estimates the frame0→early-frame rotation; the vertical
   vanishing point (VVP) gives the world-up direction u0;
3. **Baseline drawer axis**: KLT trajectories → rotation-corrected rays → PCA
   (`axis.fit_prismatic`) or RANSAC (`axis_robust.fit_prismatic_ransac`) →
   rotated into frame 0 → forced horizontal;
4. **Static-background SfM, two backends**: per-frame static masks (hand +
   moving object removed) → OpenCV `StaticSfM` and pycolmap/COLMAP each
   reconstruct camera poses in frame 0;
5. **SfM drawer axis**: KLT rays rotated into frame 0 by the SfM rotations →
   RANSAC fit → forced horizontal;
6. **Architecture-A** (`articulated_sfm.py`): shared-sliding-direction model
   `X_p + s_k·d` fitted on the moving-part trajectories, used as a voter only;
7. **4-way conservative fusion** `choose_prismatic_axis_4way`: base / SfM /
   COLMAP / art arbitrated by angular agreement + confidence (agree → average;
   strong base vs. disagreement → keep base; weak base → SfM rescue; all weak →
   ±x or Qwen prior);
8. **Door axis**: u0 × tilt 1.5; unreliable doors are replaced by the median
   door axis;
9. Per-clip incremental cache (trajectories/poses/masks; no recompute) →
   `result/predictions.json` + `out/diag_level2_release.json` + submission zip.

## Layout and modules

| File | Origin | Purpose |
|---|---|---|
| `config.py` | merged | all parameters and paths (paths overridable via `HOI_DATASET_DIR` etc.) |
| `dataset.py` | geometry stack | sequence/frame/intrinsics management, 15 fps interaction-window sampling |
| `hand.py` | geometry stack | MediaPipe hand mask (model read from `models/`; warns and degrades if missing) |
| `flow.py` | geometry stack | ORB rotation chain + residual-flow motion mask + KLT tracking |
| `cam.py` | geometry stack | ORB RANSAC camera-rotation estimation (static-background consistent rotation) |
| `vvp.py` | geometry stack | vertical vanishing point → world-up direction u0 |
| `axis.py` | geometry stack | baseline axis fitting: `fit_prismatic` plane PCA, `fit_revolute_homography` door homography (diagnostic) |
| `rot_refine.py` | geometry stack | optional rotation-chain refinement (experimental) |
| `solver.py` | trimmed | `estimate_r0_early` (frame0→early rotation) + `world_up_frame0` (VVP u0 fusion) |
| `sfm.py` | final pipeline | OpenCV static-background SfM: SIFT → two-view init → PnP registration → alternating refinement → frame-0 alignment |
| `colmap_backend.py` | final pipeline | pycolmap/COLMAP incremental SfM poses (disk cache; graceful fallback) |
| `ba_torch.py` | final pipeline | GPU full bundle adjustment (optional refinement, off by default) |
| `axis_robust.py` | final pipeline | RANSAC / IRLS weighted robust drawer-axis fitting |
| `articulated_sfm.py` | final pipeline | Architecture-A shared-sliding-direction 3D fitting (voter only) |
| `qwen_prior.py` | final pipeline | Qwen3-VL semantic prior (optional `--qwen`, lazy loading) |
| `build_predictions.py` | main | pipeline orchestration + fusion + cache + output |
| `package.py` | packaging | merge L1 types and package the challenge zip |
| `validate.py` | validation | self-consistency checks (doors near-vertical, drawers near-horizontal) |
| `variants.py` | optional | generate pure-geometry fusion variants |
| `main.py` | one-click | build + package + validate (Level 2 only) |
| `run_pipeline.py` | added | **end-to-end: L1 (level1_release) → L2 → package → validate** |
| `download_models.py` | added | pretrained-model auto-download (below) |
| `assets/level1_corrected.json` | data | Level-1 type data fallback (not a model) |

## End-to-end flow (level1_release + level2_release)

The whole challenge runs from just these two folders: `level1_release` produces
the L1 types, and `level2_release` reads that result automatically (preferred
over the bundled fallback labels) and estimates the axes.

```bash
# from the workspace root or anywhere
python level2_release/run_pipeline.py --dataset "D:\\...\\DATASET"
# wiring test (mock L1, fast baseline): run_pipeline.py --mock --no-sfm --no-colmap
```

- L1 contract: `level1_release/result/result_level1_qwen/predictions.json`
  (format `{"<clip>": {"type": ..., "confidence": ...}}`).
- `build_predictions.py` prefers that file; if absent it falls back to
  `assets/level1_corrected.json`, so each folder can also run independently.
- Staged: `--level1-only` (Level 1 only), `--level2-only` (reuse existing L1
  results).

## Pretrained models and auto-download

**No pretrained model is bundled in this folder.** Before the first run:

```bash
python download_models.py            # required: MediaPipe hand_landmarker.task (~7 MB)
python download_models.py --qwen     # optional: Qwen3-VL-4B-Instruct (~9 GB, needs huggingface_hub)
```

- `hand_landmarker.task` is downloaded from the Google MediaPipe model library
  into `models/`; if missing, the pipeline still runs (hand region not
  excluded, lower accuracy) and prints a notice at startup.
- Qwen3-VL is downloaded from Hugging Face (`--repo` to change the repo) and is
  only loaded with `--qwen`; the model directory can also point to an existing
  copy via the `HOI_QWEN_MODEL_DIR` environment variable.
- The Qwen3-VL and hand models for Level 1 are downloaded at runtime by
  `level1_release/model_utils.py` (HF first, Google fallback).

## Installation and running

```bash
# environment (same as the original solution)
conda activate blackwelltorch310        # or install requirements.txt yourself
pip install -r requirements.txt

# dataset location: default ../DATASET; override with HOI_DATASET_DIR
python download_models.py

# one-click full chain (L1 + L2, OpenCV SfM + COLMAP)
python run_pipeline.py
# Level 2 only (OpenCV SfM + COLMAP)
python main.py
# or step by step
python build_predictions.py --no-colmap   # OpenCV SfM only
python build_predictions.py --no-sfm      # ORB-chain baseline only
python build_predictions.py --qwen        # + Qwen semantic prior
python package.py && python validate.py
python variants.py                        # optional: geometric fusion variants
```

## Outputs

- `result/predictions.json` — per clip `{"type": "...", "axis": [x, y, z]}`
  (unit vector in the frame-0 camera frame)
- `submissions/level2_release.zip` — challenge submission format (type + axis only)
- `out/diag_level2_release.json` — per-clip diagnostics (base/sfm/colmap/art
  axes and confidences, u0, VVP reliability)
- `out/sfm_ply/*.ply` — static-background sparse point clouds
- `out/level2_release_cache.pkl` — incremental cache (delete after changing
  parameters)

## Notes

- Monocular SfM cannot directly triangulate *moving* drawer points: the point
  cloud is the static background, and the value of SfM is using its poses to
  rotate-correct the KLT ray directions (which is what `fit_prismatic` needs).
- The COLMAP backend needs `pycolmap`; without it the pipeline falls back to
  OpenCV SfM.
- torch is only used for Architecture-A and torch BA (optional); if missing,
  those stages are skipped and the fusion falls back.
- If you change thresholds or the L1 file, delete
  `out/level2_release_cache.pkl` and re-run.

## Results

Final leaderboard results: Level-1 accuracy **1.0 (40/40)**; Level-2
mean/median angular error **31.39° / 25.05°**.

These final results were obtained by applying a further refinement on top of
the released core pipeline. Because the dataset is dominated by kitchen scenes,
all captured from a first-person, camera-forward viewpoint, this specific
setting can cause a finely tuned model to overfit to background and motion
patterns. To avoid misleading the open-source code and to ensure good
generalization to other scenes, we open-source only the core pipeline (all of
Level 1 and the main Level-2 pipeline) and keep the final fine-tuning step
closed.

## Compliance

The solution uses only the challenge-provided data, no external data and no
manual annotation of the test set; all experiments and submissions were
conducted in full compliance with the competition rules.
