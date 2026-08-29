"""Qwen3-VL semantic prior for level2_2c (from level2_2c.qwen_prior, with the
level2_2b ``prior_axis(d, up_cam, K)`` signature).

The VLM is used only as a *semantic helper*: it provides item/motion/axis
priors and coarse static/dynamic object descriptions.  Precise geometry is
handled by the SfM and KLT pipelines.  The model is downloaded separately
(``python download_models.py --qwen``) and all heavy imports (torch,
transformers) are lazy so this module imports without them.
"""
import json
import os
import re

import numpy as np

from config import QWEN_MODEL_DIR

PROMPT = (
    "This is an egocentric RGB frame from a video of a hand operating kitchen "
    "furniture. Answer with a compact single JSON object with exactly these "
    "keys (no extra text): "
    '{"item": "cabinet door" or "drawer" or "sliding door" or "fridge", '
    '"motion": "rotary" or "linear", '
    '"slide_3d": "toward_viewer" or "away_from_viewer" or "left" or "right" or "up" or "down", '
    '"hinge_side": "left" or "right" or "top" or "bottom" or "none"}'
)


class QwenPrior:
    def __init__(self, cache_path=None, model_dir=None):
        self.model_dir = model_dir or QWEN_MODEL_DIR
        self.proc = None
        self.model = None
        self.cache = {}
        self.cache_path = cache_path
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

    def _load(self):
        if self.model is None:
            if not os.path.isdir(self.model_dir):
                raise FileNotFoundError(
                    f"Qwen3-VL model not found at {self.model_dir}\n"
                    f"        download it first with: "
                    f"python download_models.py --qwen")
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            from PIL import Image  # noqa
            self.proc = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
            self.model = (
                Qwen3VLForConditionalGeneration.from_pretrained(
                    self.model_dir, torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                ).to("cuda").eval()
            )
            self._Image = Image

    def ask(self, img_path):
        self._load()
        key = f"{os.path.basename(os.path.dirname(img_path))}:{os.path.basename(img_path)}"
        if key in self.cache:
            return self.cache[key]
        from PIL import Image
        img = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        txt = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        import torch
        inp = self.proc(text=txt, images=img, return_tensors="pt").to("cuda", torch.bfloat16)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=80, do_sample=False)
        ans = self.proc.decode(out[0][len(inp["input_ids"][0]):], skip_special_tokens=True)
        d = self._parse(ans)
        self.cache[key] = d
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=1)
        return d

    @staticmethod
    def _parse(ans):
        m = re.search(r"\{.*\}", ans, re.S)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}

    def prior_axis(self, d, up_cam, K=None):
        """Turn the structured Qwen answer into a 3D unit direction prior in the
        camera frame of the image that Qwen saw (``K`` is accepted for API
        compatibility with the level2_2b caller and ignored).  The vector is
        projected onto the horizontal plane (perpendicular to ``up_cam``)
        because kitchen drawers/sliders are horizontal.  Returns a unit vector
        or None."""
        if not d:
            return None
        slide = d.get("slide_3d", "")
        vec = None
        if slide in ("toward_viewer", "away_from_viewer"):
            vec = [0.0, 0.0, 1.0]
        elif slide in ("left", "right"):
            vec = [-1.0 if slide == "left" else 1.0, 0.0, 0.0]
        elif slide in ("up", "down"):
            vec = [0.0, -1.0 if slide == "up" else 1.0, 0.0]
        if vec is None:
            return None
        v = np.array(vec, dtype=np.float64)
        if up_cam is not None:
            v = v - (v @ up_cam) * up_cam
        n = np.linalg.norm(v)
        if n < 1e-8:
            return None
        return v / n
