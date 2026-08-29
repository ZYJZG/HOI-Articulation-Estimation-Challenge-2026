from pathlib import Path
from typing import List, Tuple


def get_sorted_frames(clip_path: str) -> List[str]:
    rgb_dir = Path(clip_path) / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"No rgb/ directory in {clip_path}")
    return sorted(
        [str(f) for f in rgb_dir.glob("*.jpg")],
        key=lambda p: int(Path(p).stem)
    )


def sample_uniform(frames: List[str], n: int = 5) -> List[str]:
    if len(frames) <= n:
        return frames
    indices = [int(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
    return [frames[i] for i in indices]


def sample_boundary(frames: List[str], n: int = 8) -> List[str]:
    if len(frames) <= n:
        return frames
    half = n // 2
    start = frames[:half]
    end = frames[-half:]
    return start + end


def get_flow_pairs(selected: List[str], gap: int = 2) -> List[Tuple[str, str]]:
    pairs = []
    for i in range(0, len(selected) - gap + 1, gap):
        pairs.append((selected[i], selected[i + gap - 1]))
    if len(pairs) == 0 and len(selected) >= 2:
        pairs.append((selected[0], selected[-1]))
    return pairs
