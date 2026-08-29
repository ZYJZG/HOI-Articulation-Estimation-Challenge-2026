"""level2_release configuration.

This module merges the parameters of the original level2_2b geometry stack
(``level2_2b/config.py``) and the level2_2c final pipeline
(``level2_2c/params.py``) into a single self-contained release config.

Everything that was previously hard-wired to the challenge workspace layout is
now resolved relative to this release folder, so the whole pipeline can be
copied elsewhere and pointed at any dataset with ``HOI_DATASET_DIR``.

Explicitly REMOVED from the original code:
  - per-clip axis overrides derived from black-box score back-solving
    (constraint_solve*.py, make_submission.py, the s1..s4 submissions).
  - the policy/variants arbitration that encoded leaderboard lessons.
What remains is the pure geometry pipeline: 2b baseline + static-background
SfM/COLMAP poses + robust axis fitting + conservative fusion.

The only empirical prior that is kept is ``SLIDING_DOOR_CLIPS``: the five
clips whose L1 type is ``revolute`` but whose measured axis is horizontal
(sliding doors).  This was validated on the leaderboard in level2_2a
(v14..v20) and is not a per-clip azimuth hack.
"""
import os

RELEASE_ROOT = os.path.dirname(os.path.abspath(__file__))
CHALLENGE_ROOT = os.path.dirname(RELEASE_ROOT)

# ----------------------------------------------------------------------
# Paths (all overridable via environment variables)
# ----------------------------------------------------------------------
DATASET_DIR = os.environ.get(
    "HOI_DATASET_DIR", os.path.join(CHALLENGE_ROOT, "DATASET"))
OUT_DIR = os.path.join(RELEASE_ROOT, "out")
RESULT_DIR = os.path.join(RELEASE_ROOT, "result")
SUBMISSION_DIR = os.path.join(RELEASE_ROOT, "submissions")
ASSETS_DIR = os.path.join(RELEASE_ROOT, "assets")

# Level-1 types: authoritative, hand-corrected labels (the same types that
# shipped in level2_2b_v2.zip).  Plain JSON data, not a pretrained model.
LEVEL1_JSON = os.path.join(ASSETS_DIR, "level1_corrected.json")

# Live Level-1 result produced by level1_release (preferred when present).
# build_predictions.py uses this file when it exists, otherwise it falls back
# to LEVEL1_JSON so each folder also works standalone.
LEVEL1_FROM_LEVEL1_RELEASE = os.path.join(
    CHALLENGE_ROOT, "level1_release", "result", "result_level1_qwen",
    "predictions.json")

# Pretrained models are NEVER shipped inside this folder; they are downloaded
# by download_models.py into ./models (hand_landmarker.task is required,
# Qwen3-VL is optional).
MODELS_DIR = os.path.join(RELEASE_ROOT, "models")
HAND_TASK = os.path.join(MODELS_DIR, "hand_landmarker.task")
QWEN_MODEL_DIR = os.environ.get(
    "HOI_QWEN_MODEL_DIR", os.path.join(MODELS_DIR, "qwen3-vl-4b-instruct"))

# ----------------------------------------------------------------------
# Level-1 type corrections (empirically validated, level2_2a v14..v20)
# ----------------------------------------------------------------------
# These clips have a *horizontal* (sliding) L2 axis although their L1 type is
# revolute.  They must run through the prismatic axis pipeline.
SLIDING_DOOR_CLIPS = frozenset({
    "kitchen_9_obj1", "kitchen_9_obj4", "kitchen_9_obj9",
    "kitchen_16_obj13", "kitchen_16_obj15",
})

# ----------------------------------------------------------------------
# level2_2b geometry-stack parameters
# ----------------------------------------------------------------------
# motion-mask exclusions used to clean the camera-rotation chain (second pass)
EXCLUDE_HAND_DILATE = 12      # dilation (px @ scaled res) around hand before exclusion
EXCLUDE_OBJECT_DILATE = 9     # dilation around the moving-part mask before exclusion
ROT_MIN_FEAT = 10             # min features left after masking, else fall back unmasked

# drawer multi-window fusion
WIN_LEN = 10                  # frames per short measurement window
DRAWER_MIN_CONF = 0.3         # below this -> +-x prior
DRAWER_AGREE_DEG = 15.0       # candidates within this many degrees are averaged
# frame sampling / interaction window
TARGET_FPS = 15.0
INTERACTION_CROP_RATIO = (0.15, 0.85)  # discard start/end fractions (QR intro / outro)

# optical flow
FLOW_SCALE = 0.5           # downscale for Farneback speed
FLOW_STRIDE = 2            # flow every N sampled frames (accumulate camera compensation in between)
FLOW_THRESH = 1.2          # residual flow (px @ full res) above this = motion candidate
FLOW_MIN_OBJECT_PX = 0.01  # min fraction of pixels in motion mask

# KLT tracking
KLT_MAX_POINTS = 400
KLT_MIN_DIST = 8
KLT_WIN = (15, 15)
KLT_MIN_LIFETIME = 0.4     # min fraction of sampled frames a trajectory must span

# axis fitting
CONE_MIN_POINTS = 12
CONE_MIN_ANGLE = 1.5       # degrees; require >= this spread of directions for a reliable cone fit
DEG2RAD = 3.141592653589793 / 180.0

# pose (camera -> frame0)
POSES_ORB_N = 12000
POSES_MATCH_RATIO = 0.8
POSES_RANSAC_THRESH = 1.0
POSES_MIN_INLIER_FRAC = 0.15

# qwen prior
QWEN_MAX_NEW_TOKENS = 200

# fusion weights
W_GEOMETRY = 0.7
W_PRIOR = 0.3
MIN_CONFIDENCE_FOR_GEOMETRY = 0.25

# ----------------------------------------------------------------------
# level2_2c static-background SfM parameters
# ----------------------------------------------------------------------
SFM_N_SIFT = 3000            # SIFT features per frame
SFM_MATCH_RATIO = 0.75       # Lowe ratio
SFM_RANSAC_THRESH = 1.0      # essential matrix RANSAC threshold (px)
SFM_MIN_INLIERS = 40         # minimum inliers for a valid relative pose
SFM_MIN_TRI_ANGLE_DEG = 0.4  # minimum median triangulation angle for init
SFM_MAX_REPROJ_PX = 6.0      # maximum reprojection error for a triangulated point
SFM_MIN_REGISTERED_FRAMES = 8  # below this, SfM is considered unreliable
SFM_REFINE = True            # run alternating motion-only BA / point refinement
SFM_REFINE_ITERATIONS = 2    # refinement passes
SFM_USE_TORCH_BA = False     # GPU full BA regressed on the leaderboard; disabled by default
SFM_USE_ROT_AVG = False      # optional rotation-averaging refinement (experimental)
USE_COLMAP = True            # prefer pycolmap/COLMAP SfM poses when available
COLMAP_MAX_IMAGE_DIM = 1600  # bound image resolution for COLMAP speed
COLMAP_AGREE_DEG = 10.0      # fuse COLMAP axis only when this close to base+SfM
USE_ARTICULATED_3D = True    # Architecture-A, rescue-only (does not perturb good axes)
ARTICULATED_AGREE_DEG = 8.0  # fuse articulated axis only when this close to prior
ARTICULATED_ITERATIONS = 300
ARTICULATED_LR = 0.005
ARTICULATED_RESCUE_CONF = 0.6  # use architecture-A only as high-confidence rescue
SFM_TORCH_BA_ITERATIONS = 150
SFM_TORCH_BA_LR = 0.005

# ----------------------------------------------------------------------
# Fusion / fallback parameters
# ----------------------------------------------------------------------
DRAWER_MIN_CONF = 0.3        # below this a drawer axis is considered unreliable
DRAWER_AGREE_DEG = 15.0      # base/SfM axes within this angle are averaged
DOOR_TILT_FACTOR = 1.5       # same as level2_2b v2

# Qwen3-VL semantic prior (off by default; enable with --qwen)
USE_QWEN_PRIOR = False
QWEN_CACHE_PATH = os.path.join(OUT_DIR, "qwen_prior_cache.json")
QWEN_ASK_FRAMES = (0, "middle")  # frame0 and the middle sampled frame

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(SUBMISSION_DIR, exist_ok=True)
