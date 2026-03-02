
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class CharbonnierLoss(nn.Module):
    """Robust L1 variant: sqrt(x^2 + eps^2) - smoother near zero."""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff**2 + self.eps**2))


class SSIMLoss(nn.Module):
    """1 - SSIM as a differentiable loss term."""
    def __init__(self, window_size=11, channels=3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer('window', self._gaussian_window(window_size, channels))

    def _gaussian_window(self, size, channels):
        import numpy as np
        sigma = 1.5
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g /= g.sum()
        window_2d = g.unsqueeze(0) * g.unsqueeze(1)  # [size, size]
        window_2d = window_2d.unsqueeze(0).unsqueeze(0)  # [1, 1, size, size]
        return window_2d.expand(channels, 1, size, size).contiguous()

    def forward(self, pred, target):
        C1, C2 = 0.01**2, 0.03**2
        pad = self.window_size // 2
        mu1 = F.conv2d(pred,   self.window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target, self.window, padding=pad, groups=self.channels)
        mu1_sq, mu2_sq = mu1**2, mu2**2
        sigma1_sq = F.conv2d(pred*pred,     self.window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target*target, self.window, padding=pad, groups=self.channels) - mu2_sq
        sigma12   = F.conv2d(pred*target,   self.window, padding=pad, groups=self.channels) - mu1*mu2
        ssim_map  = ((2*mu1*mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        return 1.0 - ssim_map.mean()


class PerceptualLoss(nn.Module):
    """
    VGG-16 feature-space perceptual loss.
    Compares relu2_2 and relu3_3 feature activations.
    """
    def __init__(self, device='cuda'):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice1 = nn.Sequential(*[vgg[i] for i in range(9)])   # relu2_2
        self.slice2 = nn.Sequential(*[vgg[i] for i in range(9, 16)])  # relu3_3
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(device)
        # ImageNet normalisation
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        self.register_buffer('mean', mean)
        self.register_buffer('std',  std)

    def _normalize(self, x):
        # x in [0, 1]
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        pred_n   = self._normalize(pred)
        target_n = self._normalize(target)
        f1_p = self.slice1(pred_n)
        f1_t = self.slice1(target_n)
        loss = F.l1_loss(f1_p, f1_t)
        f2_p = self.slice2(f1_p)
        f2_t = self.slice2(f1_t)
        loss += F.l1_loss(f2_p, f2_t)
        return loss


class InterpolationLoss(nn.Module):
    """
    Combined loss for frame interpolation:
        total = w_char * Charbonnier + w_ssim * SSIM + w_perc * Perceptual
    """
    def __init__(self, w_char=1.0, w_ssim=0.5, w_perc=0.1, device='cuda'):
        super().__init__()
        self.w_char = w_char
        self.w_ssim = w_ssim
        self.w_perc = w_perc
        self.charbonnier = CharbonnierLoss()
        self.ssim = SSIMLoss()
        self.perceptual = PerceptualLoss(device=device)

    def forward(self, pred, target):
        loss_char = self.charbonnier(pred, target)
        loss_ssim = self.ssim(pred, target)
        # perceptual expects [0,1]
        pred_01   = pred.clamp(0, 1)
        tgt_01    = target.clamp(0, 1)
        loss_perc = self.perceptual(pred_01, tgt_01)
        total = self.w_char * loss_char + self.w_ssim * loss_ssim + self.w_perc * loss_perc
        return total, {'char': loss_char.item(), 'ssim': loss_ssim.item(), 'perc': loss_perc.item()}
