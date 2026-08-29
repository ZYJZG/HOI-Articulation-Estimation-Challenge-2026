import cv2
import gc
import json
import time
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional, Tuple, Dict

from frame_sampler import get_sorted_frames, sample_uniform, get_flow_pairs
from raft_flow import compute_flow_raft, unload_raft
from flow_viz import (
    compute_raft_flow_viz, aggregate_flow_statistics,
)
from hand_utils import (
    detect_hand_landmarks, draw_hand_overlay, hand_landmarks_to_array,
    compute_hand_flow_statistics, compute_wrist_trajectory_image
)
from prompts import CLASSIFICATION_PROMPT, FORCED_CHOICE_PROMPT
import geometric_refine

_LEVEL1_QWEN_DIR = Path(__file__).resolve().parent
# Self-contained release: model/, models/ and result/ live inside this folder.
_PROJECT_DIR = _LEVEL1_QWEN_DIR
# Dataset default: prefer <release>/DATASET, fall back to the sibling
# <challenge_root>/DATASET so the release works both standalone and inside
# the original workspace layout.
_DATASET_DIR = _PROJECT_DIR / "DATASET"
if not _DATASET_DIR.exists():
    _DATASET_DIR = _PROJECT_DIR.parent / "DATASET"
_RESULT_DIR = _PROJECT_DIR / "result" / "result_level1_qwen"


def cv2_imread(path: str) -> Optional[np.ndarray]:
    img = cv2.imread(path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def cv2_resize(img: np.ndarray, max_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def format_flow_stats_text(flow_stats: Dict[str, float],
                           hand_stats: Dict[str, float]) -> str:
    lines = []
    if flow_stats:
        lines.append(f"  - Flow direction entropy: {flow_stats.get('entropy', 0):.3f} "
                     f"(higher = more chaotic/diverse motion)")
        lines.append(f"  - Flow angular circular std: {flow_stats.get('ang_circular_std', 0):.3f} "
                     f"(higher = more direction variation)")
        lines.append(f"  - Flow curl/divergence ratio: {flow_stats.get('curl_div_ratio', 0):.3f} "
                     f"(>1 = more rotational, <1 = more translational)")
        lines.append(f"  - Flow magnitude CV: {flow_stats.get('mag_cv', 0):.3f} "
                     f"(higher = more speed variation)")
        lines.append(f"  - Mean flow magnitude: {flow_stats.get('mean_mag', 0):.2f} px")
    if hand_stats:
        lines.append(f"  - Hand orientation change: {hand_stats.get('orient_change', 0):.3f} rad "
                     f"(higher = more hand rotation)")
        lines.append(f"  - Wrist trajectory linearity: {hand_stats.get('wrist_linearity', 0):.2f} "
                     f"(lower = more curved/less linear)")
        lines.append(f"  - Wrist direction variance: {hand_stats.get('wrist_dir_var', 0):.3f} "
                     f"(higher = less consistent direction)")

    return "\n".join(lines) if lines else "  (insufficient motion detected)"


def prepare_clip_images(
    clip_path: str,
    n_frames: int = 5,
    resize: Optional[int] = 384,
) -> Tuple[List[np.ndarray], str, Dict]:
    frames = get_sorted_frames(clip_path)
    if len(frames) < 2:
        return [], "", {}

    selected = sample_uniform(frames, n_frames)

    flow_pairs = get_flow_pairs(selected, gap=2)
    all_flow_stats = []
    flow_visualizations = []
    flow_arrays = []

    for pair_idx, (fp1, fp2) in enumerate(flow_pairs):
        img1_bgr = cv2.imread(fp1)
        img2_bgr = cv2.imread(fp2)
        if img1_bgr is None or img2_bgr is None:
            continue
        hsv_viz, stats, flow = compute_raft_flow_viz(img1_bgr, img2_bgr)
        if stats:
            all_flow_stats.append(stats)
        if hsv_viz is not None:
            hsv_viz_rgb = cv2.cvtColor(hsv_viz, cv2.COLOR_BGR2RGB)
            flow_visualizations.append(hsv_viz_rgb)
        if flow is not None:
            flow_arrays.append(flow)

    aggregated_flow_stats = aggregate_flow_statistics(all_flow_stats)

    unload_raft()

    annotated_images = []
    hand_pts = []
    for fp in selected:
        img = cv2.imread(fp)
        if img is None:
            continue
        lms = detect_hand_landmarks(img)
        if lms:
            h, w = img.shape[:2]
            pts = hand_landmarks_to_array(lms[0], w, h)
            hand_pts.append(pts)
            img = draw_hand_overlay(img, lms)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        label = "START" if fp == selected[0] else "END" if fp == selected[-1] else "FRAME"
        cv2.putText(img_rgb, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        annotated_images.append(img_rgb)

    hand_stats = compute_hand_flow_statistics(selected)
    flow_stats_text = format_flow_stats_text(aggregated_flow_stats, hand_stats)

    # Crop only flow visualizations to hand+motion ROI (RGB frames stay full-size for context)
    if len(hand_pts) >= 2 and flow_visualizations:
        all_pts = np.vstack(hand_pts)
        h_f0, w_f0 = cv2.imread(selected[0]).shape[:2]
        margin = 200
        x1 = max(0, int(all_pts[:, 0].min()) - margin)
        y1 = max(0, int(all_pts[:, 1].min()) - margin)
        x2 = min(w_f0, int(all_pts[:, 0].max()) + margin)
        y2 = min(h_f0, int(all_pts[:, 1].max()) + margin)

        for flow_arr in flow_arrays:
            mag = np.sqrt(flow_arr[..., 0] ** 2 + flow_arr[..., 1] ** 2)
            ys, xs = np.where(mag > 1.0)
            if len(ys) > 0:
                x1 = min(x1, int(xs.min()))
                y1 = min(y1, int(ys.min()))
                x2 = max(x2, int(xs.max()))
                y2 = max(y2, int(ys.max()))

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_f0, x2), min(h_f0, y2)

        cropped = []
        for img in flow_visualizations:
            h_img, w_img = img.shape[:2]
            cx1, cx2 = max(0, x1), min(w_img, x2)
            cy1, cy2 = max(0, y1), min(h_img, y2)
            if cx2 > cx1 and cy2 > cy1:
                crop = img[cy1:cy2, cx1:cx2]
            else:
                crop = img
            cv2.putText(crop, "OPTICAL FLOW (HSV: hue=direction, brightness=speed)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cropped.append(crop)
        flow_visualizations = cropped

    # Restored: point trajectory overlay
    if len(selected) >= 2:
        first_frame = cv2.imread(selected[0])
        if first_frame is not None:
            from trajectory_viz import draw_trajectory_overlay
            traj_result = draw_trajectory_overlay(selected)
            if traj_result is not None:
                traj_viz = cv2.cvtColor(traj_result, cv2.COLOR_BGR2RGB)
                annotated_images.append(traj_viz)

    wrist_traj = compute_wrist_trajectory_image(selected)
    if wrist_traj is not None:
        wrist_traj_rgb = cv2.cvtColor(wrist_traj, cv2.COLOR_BGR2RGB)
        annotated_images.append(wrist_traj_rgb)

    all_images = annotated_images + flow_visualizations

    if resize is not None:
        all_images = [cv2_resize(img, resize) for img in all_images]

    return all_images, flow_stats_text, aggregated_flow_stats


def process_clip(
    clip_path: str,
    classifier,
    use_ensemble: bool = True,
    verbose: bool = False,
    resize: int = 384,
    n_frames: int = 5,
    apply_refine: bool = True,
) -> dict:
    fallback_configs = [
        {"resize": resize, "n_frames": n_frames},
        {"resize": 288, "n_frames": n_frames},
        {"resize": 224, "n_frames": min(3, n_frames)},
        {"resize": 224, "n_frames": 2},
    ]

    last_error = None
    for cfg in fallback_configs:
        try:
            images, flow_stats_text, _ = prepare_clip_images(
                clip_path, n_frames=cfg["n_frames"], resize=cfg["resize"],
            )
            if not images:
                return {"type": "prismatic", "raw": "no_images", "confidence": 0.0}

            if verbose and cfg != fallback_configs[0]:
                print(f"  Fallback: resize={cfg['resize']} frames={cfg['n_frames']} ({len(images)} images)")

            if use_ensemble:
                result = classifier.predict_ensemble(images, flow_stats_text=flow_stats_text)
                label = result["label"] if result["label"] else "prismatic"
                confidence = result.get("confidence", 0.5)
            else:
                prompt = CLASSIFICATION_PROMPT.format(flow_stats_text=flow_stats_text)
                result = classifier.predict(images, prompt=prompt, parse_label=True)
                label = result["label"] if result["label"] else "prismatic"
                confidence = result.get("confidence", 0.5)

            if verbose:
                clip_name = Path(clip_path).name
                raw = result.get("raw", "")[:120]
                print(f"  [{clip_name}] label={label} conf={confidence:.2f} | raw={raw}")

            # --------------------------------------------------------------
            # General geometric refinement (one-way drawer rescue).
            #   * wrist-trajectory straightness (hand slides straight)
            #   * structure evidence (START/END ROI: "drawer with rails")
            # Only ever flips revolute -> prismatic, never the reverse, so it
            # can only repair the model's known door bias.
            # --------------------------------------------------------------
            wrist_straightness = None
            structure_type = None
            track_dir_circ = None
            if apply_refine:
                try:
                    wrist = geometric_refine.compute_wrist_straightness(
                        geometric_refine.get_clip_frames(clip_path)
                    )
                    wrist_straightness = wrist.get("straightness")
                    track_dir_circ = geometric_refine.compute_track_dir_circ(clip_path)
                except Exception:
                    wrist_straightness = None
                    track_dir_circ = None

                # The structure check only matters as a drawer rescue for a
                # "revolute" model label, so it is skipped otherwise (saves a
                # VLM call for the clips already classified as prismatic).
                if label == "revolute":
                    try:
                        roi = geometric_refine.extract_structure_roi(clip_path)
                        if roi is not None:
                            sres = classifier.predict_structure([roi])
                            structure_type = sres.get("label")
                    except Exception:
                        structure_type = None

                final_label = geometric_refine.refine_label(
                    label, wrist_straightness, structure_type, track_dir_circ
                )
                if verbose and final_label != label:
                    print(f"  [refine] {label} -> {final_label} "
                          f"(wrist_straightness={wrist_straightness}, "
                          f"structure={structure_type}, "
                          f"track_dir_circ={track_dir_circ})")
                label = final_label

            return {"type": label, "confidence": confidence}

        except torch.cuda.OutOfMemoryError as e:
            last_error = e
            if verbose:
                print(f"  OOM, falling back...")
            clear_gpu_cache()
        except RuntimeError as e:
            if "CUDA out of memory" in str(e) or "out of memory" in str(e).lower():
                last_error = e
                if verbose:
                    print(f"  OOM, falling back...")
                clear_gpu_cache()
            else:
                raise

    print(f"  ERROR: all fallbacks exhausted: {last_error}")
    return {"type": "prismatic", "confidence": 0.0, "raw": "oom"}


def clear_gpu_cache(device: str = "cuda"):
    if device != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    gc.collect()


def process_dataset(
    dataset_root: str,
    model_dir: str = None,
    use_ensemble: bool = True,
    use_mock: bool = False,
    verbose: bool = False,
    max_clips: Optional[int] = None,
    resize: int = 384,
    n_frames: int = 5,
    apply_refine: bool = True,
    device: str = None,
    temperature: float = 0.0,
) -> dict:
    root = Path(dataset_root)
    clip_dirs = sorted([
        d for d in root.iterdir()
        if d.is_dir() and (d / "rgb").exists()
    ])
    if max_clips:
        clip_dirs = clip_dirs[:max_clips]

    print(f"[Dataset] Found {len(clip_dirs)} clips")

    if use_mock:
        from qwen_classifier import MockQwen3VLClassifier
        classifier = MockQwen3VLClassifier(verbose=verbose)
    else:
        from qwen_classifier import Qwen3VLClassifier
        classifier = Qwen3VLClassifier(
            model_dir=model_dir,   # None -> auto-download from HF if missing
            verbose=verbose,
            device=device,
            temperature=temperature,
        )

    predictions = {}
    for i, clip_dir in enumerate(clip_dirs):
        print(f"\n[{i+1}/{len(clip_dirs)}] Processing {clip_dir.name}...")
        t0 = time.time()

        pred = {"type": "prismatic", "confidence": 0.0}
        try:
            pred = process_clip(
                str(clip_dir),
                classifier,
                use_ensemble=use_ensemble,
                verbose=verbose,
                resize=resize,
                n_frames=n_frames,
                apply_refine=apply_refine,
            )
            predictions[clip_dir.name] = pred
        except Exception as e:
            print(f"  ERROR: {e}")
            clear_gpu_cache()
            predictions[clip_dir.name] = {"type": "prismatic", "confidence": 0.0}

        if classifier.device == "cuda":
            clear_gpu_cache(classifier.device)

        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s -> {pred.get('type', 'N/A')} (conf={pred.get('confidence', 0):.2f})")

    return predictions


def main():
    parser = argparse.ArgumentParser(description="Level 1 - Qwen3-VL Classification (Improved)")
    parser.add_argument("--dataset", type=str, default=str(_DATASET_DIR),
                        help="Path to dataset root")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to Qwen3-VL model directory")
    parser.add_argument("--strategy", type=str, default="ensemble",
                        choices=["ensemble", "cot", "forced"],
                        help="Inference strategy")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock classifier (no real model)")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")
    parser.add_argument("--max-clips", type=int, default=None,
                        help="Max clips to process")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for predictions.json")
    parser.add_argument("--resize", type=int, default=384,
                        help="Max image size for resizing (default: 384)")
    parser.add_argument("--n-frames", type=int, default=5,
                        help="Number of frames to sample per clip (default: 5)")
    parser.add_argument("--no-refine", action="store_true",
                        help="Disable the geometric refinement (wrist straightness + structure)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device for inference (default: cuda if available, else cpu)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Generation temperature (default 0.0 = deterministic greedy)")
    args = parser.parse_args()

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else None

    # Deterministic inference: fixed seeds + deterministic cuDNN, so the
    # pipeline is reproducible run-to-run (temperature is 0.0 by default).
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    print("=" * 60)
    print("HOI Articulation Estimation - Level 1 (Qwen3-VL v2)")
    print(f"Dataset: {args.dataset}")
    print(f"Strategy: {args.strategy}")
    print(f"Device: {device}" + (f" ({gpu_name})" if gpu_name else ""))
    print(f"Image resize: {args.resize}")
    print(f"Frames per clip: {args.n_frames}")
    print("=" * 60)

    t0 = time.time()
    predictions = process_dataset(
        dataset_root=args.dataset,
        model_dir=args.model,
        use_ensemble=(args.strategy == "ensemble"),
        use_mock=args.mock,
        verbose=args.verbose,
        max_clips=args.max_clips,
        resize=args.resize,
        n_frames=args.n_frames,
        apply_refine=not args.no_refine,
        device=device,
        temperature=args.temperature,
    )
    total_time = time.time() - t0

    revolute_count = sum(1 for v in predictions.values() if v.get("type") == "revolute")
    prismatic_count = sum(1 for v in predictions.values() if v.get("type") == "prismatic")
    avg_conf = float(np.mean([v.get("confidence", 0) for v in predictions.values()]))
    print(f"\nResults: Revolute={revolute_count}  Prismatic={prismatic_count}")
    print(f"Avg confidence: {avg_conf:.3f}")
    print(f"Total time: {total_time:.1f}s (avg {total_time/len(predictions):.1f}s/clip)")

    output_path = args.output or str(_RESULT_DIR / "predictions.json")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"\nSaved {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
