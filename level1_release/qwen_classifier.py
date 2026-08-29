import gc
import re
import time
import json
import contextlib
import torch
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Union

from transformers import Qwen3VLProcessor, Qwen3VLForConditionalGeneration

from prompts import (
    SYSTEM_PROMPT, CLASSIFICATION_PROMPT, FORCED_CHOICE_PROMPT, STRUCTURE_PROMPT
)
from model_utils import resolve_qwen_model_dir


RELEASE_DIR = Path(__file__).resolve().parent


def log_memory(tag: str = "", device: str = "cuda"):
    if device != "cuda" or not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"  [MEM {tag}] allocated={allocated:.2f}GB reserved={reserved:.2f}GB")


def clear_gpu_cache(device: str = "cuda"):
    if device != "cuda" or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    gc.collect()


class Qwen3VLClassifier:
    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        verbose: bool = False,
        mem_efficient: bool = True,
        seed: int = 42,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        # temperature 0 -> greedy decoding (deterministic), no sampling.
        self.temperature = temperature
        self.verbose = verbose
        self.mem_efficient = mem_efficient

        if model_dir is None:
            model_dir = resolve_qwen_model_dir(RELEASE_DIR)
        self.model_dir = model_dir

        # Deterministic inference: fixed seeds.  Greedy decoding (temperature
        # 0) already avoids sampling, but seeding also makes any fallback path
        # reproducible.
        torch.manual_seed(seed)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"[Qwen3VL] Loading model from {model_dir}...")
        t0 = time.time()

        self.processor = Qwen3VLProcessor.from_pretrained(model_dir)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            attn_implementation="eager",
        ).to(device)
        self.model.eval()
        if mem_efficient and device == "cuda" and hasattr(self.model, 'vision_model'):
            try:
                self.model.vision_model.to(memory_format=torch.channels_last)
            except Exception:
                pass

        log_memory("after_load", device)
        print(f"[Qwen3VL] Loaded in {time.time() - t0:.1f}s (device={device}, dtype={dtype})")

    @torch.inference_mode()
    def predict(
        self,
        images: List[np.ndarray],
        prompt: str = CLASSIFICATION_PROMPT,
        system_prompt: Optional[str] = SYSTEM_PROMPT,
        parse_label: bool = True,
    ) -> Union[str, Dict]:
        clear_gpu_cache(self.device)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        content = []
        content.append({"type": "text", "text": prompt})

        for img in images:
            content.append({"type": "image", "image": img})

        messages.append({"role": "user", "content": content})

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        n_patches = inputs.get("pixel_values", torch.tensor([0])).shape[0]
        if self.verbose:
            print(f"[Qwen3VL] Input text length: {len(text)} chars")
            print(f"[Qwen3VL] Input images: {len(images)}  total_patches: {n_patches}")
            log_memory("before_gen", self.device)

        use_amp = self.device == "cuda" and self.dtype in (torch.float16, torch.bfloat16)
        autocast_ctx = (torch.autocast(device_type="cuda", dtype=self.dtype)
                        if use_amp else contextlib.nullcontext())
        with autocast_ctx:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                top_p=0.9,
                use_cache=True,
            )

        generated_ids = generated_ids[0][inputs["input_ids"].shape[1]:]
        output_text = self.processor.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        del inputs, generated_ids
        clear_gpu_cache(self.device)

        if self.verbose:
            print(f"[Qwen3VL] Raw output: {output_text[:300]}")

        if parse_label:
            label, confidence = self._parse_label(output_text)
            return {"raw": output_text, "label": label, "confidence": confidence}

        return {"raw": output_text}

    @torch.inference_mode()
    def predict_ensemble(
        self,
        images: List[np.ndarray],
        flow_stats_text: str = "",
    ) -> Dict:
        coT_prompt = CLASSIFICATION_PROMPT.format(flow_stats_text=flow_stats_text)
        forced_prompt = FORCED_CHOICE_PROMPT.format(flow_stats_text=flow_stats_text)

        results = []
        for prompt in [coT_prompt, forced_prompt]:
            result = self.predict(images, prompt=prompt, parse_label=True)
            results.append(result)
            if self.verbose:
                print(f"  Prompt result: {result['label']} (conf={result['confidence']:.2f})")

        labels = [r["label"] for r in results if r["label"] is not None]
        confidences = [r["confidence"] for r in results if r["confidence"] is not None]

        if not labels:
            return {"label": "prismatic", "confidence": 0.0, "details": results}

        revolute_count = labels.count("revolute")
        prismatic_count = labels.count("prismatic")

        if revolute_count > prismatic_count:
            final = "revolute"
        elif prismatic_count > revolute_count:
            final = "prismatic"
        else:
            final = results[0]["label"] if results[0]["label"] else "prismatic"

        avg_confidence = float(np.mean(confidences)) if confidences else 0.0

        return {
            "label": final,
            "confidence": avg_confidence,
            "votes": {"revolute": revolute_count, "prismatic": prismatic_count},
            "details": results,
        }

    @torch.inference_mode()
    def predict_structure(self, images: List[np.ndarray]) -> Dict:
        """Run the structure prompt (START vs END ROI) and return the parsed
        structure judgement.

        Returns a dict with ``structure`` ("drawer with rails" / "door with
        hinge"), ``label`` ("prismatic" / "revolute" / None) and the raw text.
        """
        result = self.predict(images, prompt=STRUCTURE_PROMPT, parse_label=False)
        raw = result.get("raw", "")
        structure, label = self._parse_structure(raw)
        return {"raw": raw, "structure": structure, "label": label}

    @staticmethod
    def _parse_structure(text: str) -> Tuple[Optional[str], Optional[str]]:
        text_lower = (text or "").lower()
        structure = None
        m = re.search(r"structure\s*:\s*(drawer|door)", text_lower)
        if m:
            structure = "drawer with rails" if m.group(1) == "drawer" else "door with hinge"

        label = None
        m = re.search(r"joint type\s*:\s*(prismatic|revolute)", text_lower)
        if m:
            label = m.group(1)
        elif "drawer" in text_lower:
            label = "prismatic"
        elif "door" in text_lower:
            label = "revolute"

        return structure, label

    @staticmethod
    def _parse_label(text: str) -> Tuple[Optional[str], float]:
        text_lower = text.lower().strip()

        patterns = [
            r"classification\s*:\s*(revolute|prismatic)",
            r"classification[^:]*is\s*(revolute|prismatic)",
            r"answer\s*:\s*(revolute|prismatic)",
            r"final\s*verdict\s*:\s*(revolute|prismatic)",
            r"\b(revolute|prismatic)\s+joint",
        ]

        label = None
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                label = match.group(1).lower()
                break

        if label is None:
            if text_lower.startswith("revolute") or text_lower.startswith("prismatic"):
                label = text_lower.split()[0]
            elif "\nrevolute" in text_lower or "\nprismatic" in text_lower:
                lines = text_lower.split("\n")
                for line in lines:
                    line = line.strip()
                    if line in ("revolute", "prismatic"):
                        label = line
                        break

        if label is None:
            return None, 0.0

        confidence_texts = re.findall(r'confidence[:\s]+(\d+(?:\.\d+)?)', text_lower)
        if confidence_texts:
            confidence = min(float(confidence_texts[-1]), 1.0)
        else:
            confidence = 0.7

        certainty_markers = {
            "revolute": ["clearly revolute", "definitely revolute", "certainly revolute",
                        "strongly indicates revolute", "high confidence.*revolute",
                        "confident.*revolute", "clearly a door", "clearly rotating"],
            "prismatic": ["clearly prismatic", "definitely prismatic", "certainly prismatic",
                         "strongly indicates prismatic", "high confidence.*prismatic",
                         "confident.*prismatic", "clearly a drawer", "clearly sliding"],
        }
        for marker in certainty_markers.get(label, []):
            if re.search(marker, text_lower):
                confidence = min(confidence + 0.15, 1.0)
                break

        uncertainty_markers = ["not sure", "uncertain", "unclear", "difficult to tell",
                              "ambiguous", "might be", "could be", "possibly",
                              "low confidence", "hard to determine"]
        for marker in uncertainty_markers:
            if marker in text_lower:
                confidence = max(confidence - 0.2, 0.1)
                break

        return label, round(confidence, 3)


class MockQwen3VLClassifier:
    def __init__(self, **kwargs):
        print("[MockQwen3VL] Using mock classifier (no real model)")
        self.verbose = kwargs.get("verbose", False)
        self.device = "cpu"

    def predict(self, images, prompt="", system_prompt=None, parse_label=True):
        import random
        label = random.choice(["revolute", "prismatic"])
        result = {"raw": f"Mock output: {label}", "label": label, "confidence": 0.5}
        if self.verbose:
            print(f"[MockQwen3VL] predict -> {label}")
        return result

    def predict_ensemble(self, images, flow_stats_text=""):
        import random
        label = random.choice(["revolute", "prismatic"])
        return {"label": label, "confidence": 0.5, "votes": {"revolute": 1, "prismatic": 1}, "details": []}
