"""MediaPipe hand masking (from level2_2b.hand).

The hand_landmarker.task model is NOT shipped in this folder: download it with
    python download_models.py
If it is missing the pipeline still runs but with degraded quality (the hand
region is then not excluded from the rotation chain / static masks).
"""
import os

import cv2
import numpy as np

from config import HAND_TASK, FLOW_SCALE


class HandMasker:
    def __init__(self, task_path=HAND_TASK):
        self.landmarker = None
        if not os.path.exists(task_path):
            print(f"[hand] hand landmarker model not found at {task_path}\n"
                  f"        run `python download_models.py` to fetch it "
                  f"(required for best quality; continuing without hand masks)")
        else:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
                base = mp_python.BaseOptions(model_asset_path=task_path)
                opts = vision.HandLandmarkerOptions(
                    base_options=base, num_hands=2,
                    min_hand_detection_confidence=0.3,
                    min_hand_presence_confidence=0.3,
                )
                self.landmarker = vision.HandLandmarker.create_from_options(opts)
                self._mp = mp
            except Exception as e:
                print("[hand] hand masker unavailable:", e)
                self.landmarker = None

    def mask_for(self, rgb, scale=FLOW_SCALE, dilate=12):
        """Convex hull of hand landmarks -> binary mask at scaled res."""
        if self.landmarker is None:
            return None
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(img)
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        if not res.hand_landmarks:
            return None
        for lm in res.hand_landmarks:
            pts = np.array([[l.x * w, l.y * h] for l in lm], np.float32).astype(int)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 255)
        if scale != 1.0:
            mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        if dilate > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
            mask = cv2.dilate(mask, k)
        return mask.astype(bool)
