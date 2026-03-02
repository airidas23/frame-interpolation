
import torch
import torch.nn.functional as F


def make_grid(B, H, W, device):
    """Create normalized meshgrid [-1, 1] for grid_sample."""
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=-1)  # [H, W, 2]
    return grid.unsqueeze(0).expand(B, -1, -1, -1)  # [B, H, W, 2]


def warp_frame(frame, flow, mode='bilinear', padding_mode='border'):
    """
    Warp frame using optical flow via differentiable grid_sample.
    Args:
        frame: [B, C, H, W] - image or feature map to warp
        flow:  [B, 2, H, W] - flow field in pixels (dx, dy)
    Returns:
        warped: [B, C, H, W]
    """
    B, C, H, W = frame.shape
    device = frame.device

    # Convert pixel-space flow to normalized [-1, 1] offsets
    norm_dx = flow[:, 0] / ((W - 1) / 2.0)  # [B, H, W]
    norm_dy = flow[:, 1] / ((H - 1) / 2.0)

    base_grid = make_grid(B, H, W, device)  # [B, H, W, 2]
    # flow offsets: grid_sample expects (x, y) in last dim
    offset = torch.stack([norm_dx, norm_dy], dim=-1)  # [B, H, W, 2]
    sample_grid = base_grid + offset
    sample_grid = sample_grid.clamp(-1, 1)

    warped = F.grid_sample(
        frame,
        sample_grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True
    )
    return warped


def interpolate_with_flow(img_t0, img_t1, fwd_flow, bwd_flow, alpha=0.5, occ_mask=None):
    """
    Produce intermediate frame at time alpha using bidirectional warping.

    Algorithm:
        warped_fwd = warp(img_t0,  alpha * fwd_flow)   # t0 -> t+alpha
        warped_bwd = warp(img_t1, (1-alpha) * bwd_flow) # t1 -> t+alpha (reversed)
        blended    = (1-alpha)*warped_fwd + alpha*warped_bwd

    Args:
        img_t0, img_t1: [B, 3, H, W] float tensors
        fwd_flow: [B, 2, H, W]  flow from t0 -> t1
        bwd_flow: [B, 2, H, W]  flow from t1 -> t0
        alpha: interpolation time in [0, 1]
        occ_mask: [B, 1, H, W] optional occlusion mask
    Returns:
        blended: [B, 3, H, W]
        warped_fwd: [B, 3, H, W]
        warped_bwd: [B, 3, H, W]
    """
    warped_fwd = warp_frame(img_t0,  alpha * fwd_flow)
    warped_bwd = warp_frame(img_t1, -(1.0 - alpha) * bwd_flow)

    if occ_mask is not None:
        # In occluded regions prefer the non-occluded source
        # occ_mask = 1 where forward-warped is unreliable
        weight_fwd = (1.0 - occ_mask) * (1.0 - alpha)
        weight_bwd = occ_mask * alpha + (1.0 - occ_mask) * alpha
        total = weight_fwd + weight_bwd + 1e-8
        blended = (weight_fwd * warped_fwd + weight_bwd * warped_bwd) / total
    else:
        blended = (1.0 - alpha) * warped_fwd + alpha * warped_bwd

    return blended, warped_fwd, warped_bwd
