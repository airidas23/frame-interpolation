
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights


def load_raft(device='cuda', small=False):
    """Load pretrained RAFT model from torchvision."""
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=True)
    model = model.to(device).eval()
    return model


@torch.no_grad()
def compute_flow(model, img1, img2, device='cuda', num_flow_updates=20):
    """
    Compute optical flow from img1 -> img2 using RAFT.
    Args:
        img1, img2: torch tensors [B, 3, H, W], float32, range [0, 255]
        num_flow_updates: RAFT refinement iterations
    Returns:
        flow: [B, 2, H, W]  (dx, dy in pixels)
    """
    img1 = img1.to(device)
    img2 = img2.to(device)
    # RAFT returns list of flow predictions (coarse to fine)
    flow_predictions = model(img1, img2, num_flow_updates=num_flow_updates)
    return flow_predictions[-1]  # finest prediction


@torch.no_grad()
def compute_bidirectional_flow(model, img1, img2, device='cuda'):
    """
    Compute flow both directions:
        F_fwd: img1 -> img2
        F_bwd: img2 -> img1
    Returns:
        fwd_flow, bwd_flow: each [B, 2, H, W]
    """
    fwd_flow = compute_flow(model, img1, img2, device)
    bwd_flow = compute_flow(model, img2, img1, device)
    return fwd_flow, bwd_flow


def flow_to_color(flow, max_flow=None):
    """
    Convert optical flow to RGB color visualization (HSV wheel).
    Args:
        flow: numpy array [H, W, 2] or torch tensor [2, H, W]
    Returns:
        color image: numpy uint8 [H, W, 3]
    """
    if isinstance(flow, torch.Tensor):
        flow = flow.detach().cpu().numpy()
        if flow.ndim == 3 and flow.shape[0] == 2:
            flow = flow.transpose(1, 2, 0)  # [H, W, 2]

    H, W = flow.shape[:2]
    fx, fy = flow[..., 0], flow[..., 1]

    magnitude = np.sqrt(fx**2 + fy**2)
    angle = np.arctan2(fy, fx)  # [-pi, pi]

    if max_flow is None:
        max_flow = magnitude.max() + 1e-8

    # HSV: hue = direction, sat = 1, value = normalized magnitude
    hsv = np.zeros((H, W, 3), dtype=np.float32)
    hsv[..., 0] = (angle + np.pi) / (2 * np.pi) * 180  # [0, 180] for OpenCV
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude / max_flow * 255, 0, 255)

    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return rgb


def compute_occlusion_mask(fwd_flow, bwd_flow, threshold=1.0):
    """
    Forward-backward consistency check to detect occlusions.
    Pixels where fwd+bwd cycle error > threshold are considered occluded.
    Args:
        fwd_flow, bwd_flow: [B, 2, H, W] torch tensors
    Returns:
        occ_mask: [B, 1, H, W] float tensor, 1 = occluded
    """
    from .warp_utils import warp_frame
    # Warp bwd_flow with fwd_flow and check consistency
    warped_bwd = warp_frame(bwd_flow, fwd_flow)
    cycle = fwd_flow + warped_bwd  # should be ~0 if no occlusion
    cycle_error = (cycle[:, 0]**2 + cycle[:, 1]**2).sqrt().unsqueeze(1)
    occ_mask = (cycle_error > threshold).float()
    return occ_mask
