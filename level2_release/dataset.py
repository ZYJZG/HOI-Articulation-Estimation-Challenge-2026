"""Sequence / frame / intrinsics management (from level2_2b.dataset).

No pretrained models involved.
"""
import glob
import json
import os

import cv2
import numpy as np

from config import DATASET_DIR, TARGET_FPS, INTERACTION_CROP_RATIO


def load_intrinsics(seq_dir):
    with open(os.path.join(seq_dir, "intrinsics.json")) as f:
        d = json.load(f)
    K = np.array(d["K"], dtype=np.float64)
    width, height = d["width"], d["height"]
    return K, width, height


def list_sequences():
    return sorted(
        p
        for p in glob.glob(os.path.join(DATASET_DIR, "kitchen_*"))
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "intrinsics.json"))
    )


class Sequence:
    def __init__(self, seq_dir):
        self.seq_dir = seq_dir
        self.name = os.path.basename(seq_dir)
        self.frames = sorted(glob.glob(os.path.join(seq_dir, "rgb", "*.jpg")))
        self.K, self.width, self.height = load_intrinsics(seq_dir)
        # timestamps (ns) parsed from filenames
        self.ts = np.array(
            [int(os.path.splitext(os.path.basename(f))[0]) for f in self.frames],
            dtype=np.int64,
        )

    def fps(self):
        if len(self.ts) < 2:
            return 30.0
        dt = (self.ts[-1] - self.ts[0]) * 1e-9
        return (len(self.ts) - 1) / max(dt, 1e-6)

    def sample_indices(self, target_fps=TARGET_FPS):
        """Return indices into self.frames sampled at ~target_fps, restricted to the
        interaction window (middle part of the clip)."""
        n = len(self.frames)
        a = int(round(n * INTERACTION_CROP_RATIO[0]))
        b = int(round(n * INTERACTION_CROP_RATIO[1]))
        fps = self.fps()
        step = max(1, int(round(fps / target_fps)))
        idx = list(range(a, b, step))
        if len(idx) < 2:
            idx = list(range(a, b))
        return np.array(idx, dtype=np.int64)

    def read(self, i):
        img = cv2.imread(self.frames[i])
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    for s in list_sequences():
        seq = Sequence(s)
        idx = seq.sample_indices()
        print(f"{seq.name:20s} n={len(seq.frames):4d} fps={seq.fps():5.1f} "
              f"sampled={len(idx):3d} t=[{seq.ts[0]*1e-9:7.1f},{seq.ts[-1]*1e-9:7.1f}]s")
