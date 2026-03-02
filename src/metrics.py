
import torch
import torch.nn.functional as F
import numpy as np
from math import log10


def psnr(pred, target, max_val=1.0):
    """
    Peak Signal-to-Noise Ratio (higher is better).
    Args:
        pred, target: [B, C, H, W] tensors in [0, 1]
    Returns:
        float (mean over batch)
    """
    mse = F.mse_loss(pred, target, reduction='none').mean(dim=[1,2,3])
    psnr_vals = 10.0 * torch.log10(max_val**2 / (mse + 1e-10))
    return psnr_vals.mean().item()


def ssim(pred, target, window_size=11):
    """
    Structural Similarity Index (higher is better).
    """
    C1, C2 = 0.01**2, 0.03**2
    channels = pred.shape[1]
    # Gaussian window
    sigma = 1.5
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - window_size//2
    g = torch.exp(-(coords**2) / (2*sigma**2))
    g /= g.sum()
    window = (g.unsqueeze(0) * g.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    window = window.expand(channels, 1, -1, -1)

    pad = window_size // 2
    mu1 = F.conv2d(pred,   window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq = mu1**2, mu2**2
    s1  = F.conv2d(pred*pred,     window, padding=pad, groups=channels) - mu1_sq
    s2  = F.conv2d(target*target, window, padding=pad, groups=channels) - mu2_sq
    s12 = F.conv2d(pred*target,   window, padding=pad, groups=channels) - mu1*mu2
    ssim_map = ((2*mu1*mu2 + C1)*(2*s12 + C2)) / ((mu1_sq+mu2_sq+C1)*(s1+s2+C2))
    return ssim_map.mean().item()


def compute_all_metrics(pred, target):
    """
    Compute PSNR and SSIM together.
    pred, target: [B, C, H, W] float tensors in [0, 1]
    Returns dict.
    """
    p = psnr(pred, target)
    s = ssim(pred, target)
    result = {'PSNR': p, 'SSIM': s}
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='alex').to(pred.device)
        with torch.no_grad():
            lp = loss_fn(pred*2-1, target*2-1).mean().item()
        result['LPIPS'] = lp
    except ImportError:
        pass
    return result
