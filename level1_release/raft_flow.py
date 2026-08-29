import torch
import numpy as np
from typing import Tuple, Optional, List

_RAFT_MODEL: Optional[torch.nn.Module] = None
_RAFT_DEVICE: Optional[torch.device] = None


def _load_raft_model():
    global _RAFT_MODEL, _RAFT_DEVICE
    if _RAFT_MODEL is not None:
        return _RAFT_MODEL, _RAFT_DEVICE

    _RAFT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [RAFT] Loading model on {_RAFT_DEVICE} ...")

    try:
        from torchvision.models.optical_flow import Raft_Large_Weights
        import torchvision
        _RAFT_MODEL = torchvision.models.optical_flow.raft_large(
            weights=Raft_Large_Weights.DEFAULT, progress=False
        )
    except (ImportError, OSError):
        _RAFT_MODEL = torch.hub.load(
            "pytorch/vision", "raft_large", pretrained=True, verbose=False
        )

    _RAFT_MODEL = _RAFT_MODEL.to(_RAFT_DEVICE)
    _RAFT_MODEL.eval()
    print(f"  [RAFT] Model loaded.")
    return _RAFT_MODEL, _RAFT_DEVICE


def unload_raft():
    global _RAFT_MODEL, _RAFT_DEVICE
    if _RAFT_MODEL is not None:
        del _RAFT_MODEL
        _RAFT_MODEL = None
        _RAFT_DEVICE = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
        print("  [RAFT] Model unloaded, GPU memory freed.")


def compute_flow_raft(
    frame1: np.ndarray, frame2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model, device = _load_raft_model()

    img1 = torch.from_numpy(frame1[..., ::-1].copy()).permute(2, 0, 1).float()
    img2 = torch.from_numpy(frame2[..., ::-1].copy()).permute(2, 0, 1).float()

    img1 = img1.unsqueeze(0).to(device)
    img2 = img2.unsqueeze(0).to(device)

    with torch.no_grad():
        flow = model(img1, img2)[-1]

    flow = flow.squeeze(0).permute(1, 2, 0).cpu().numpy()
    u, v = flow[..., 0], flow[..., 1]
    mag = np.sqrt(u ** 2 + v ** 2)
    ang = np.arctan2(v, u)

    return flow, mag, ang


def compute_flow_batch(
    frame_pairs: List[Tuple[np.ndarray, np.ndarray]],
    batch_size: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    model, device = _load_raft_model()
    results = []

    for start in range(0, len(frame_pairs), batch_size):
        batch = frame_pairs[start:start + batch_size]
        imgs1, imgs2 = [], []
        for f1, f2 in batch:
            imgs1.append(torch.from_numpy(f1[..., ::-1].copy()).permute(2, 0, 1).float())
            imgs2.append(torch.from_numpy(f2[..., ::-1].copy()).permute(2, 0, 1).float())

        imgs1 = torch.stack(imgs1).to(device)
        imgs2 = torch.stack(imgs2).to(device)

        with torch.no_grad():
            flows = model(imgs1, imgs2)[-1]

        for i in range(flows.shape[0]):
            flow = flows[i].permute(1, 2, 0).cpu().numpy()
            u, v = flow[..., 0], flow[..., 1]
            mag = np.sqrt(u ** 2 + v ** 2)
            ang = np.arctan2(v, u)
            results.append((flow, mag, ang))

    return results
