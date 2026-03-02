
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────
# U-Net building blocks
# ──────────────────────────────────────────────────────
class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self, x): return self.net(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            ConvBnRelu(in_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )
    def forward(self, x): return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x): return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_ch + skip_ch, out_ch)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
            self.conv = DoubleConv(in_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        # pad if necessary
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ──────────────────────────────────────────────────────
# Refinement U-Net
# ──────────────────────────────────────────────────────
class RefinementUNet(nn.Module):
    """
    U-Net that takes:
        - warped_fwd  [B, 3, H, W]
        - warped_bwd  [B, 3, H, W]
        - flow_fwd    [B, 2, H, W]
        - flow_bwd    [B, 2, H, W]
        - occ_mask    [B, 1, H, W]  (optional, zeros if not provided)
    Total input channels: 3+3+2+2+1 = 11
    Outputs:
        - refined frame [B, 3, H, W]  in [0, 1]
        - blend_mask    [B, 1, H, W]  sigmoid (optional use)
    """
    def __init__(self, in_channels=11, base_ch=64, bilinear=True):
        super().__init__()
        b = base_ch
        self.inc  = DoubleConv(in_channels, b)       # 64
        self.d1   = Down(b,   b*2)                    # 128
        self.d2   = Down(b*2, b*4)                    # 256
        self.d3   = Down(b*4, b*8)                    # 512
        self.bot  = Down(b*8, b*8)                    # 512 (bottleneck)

        self.u3   = Up(b*8, b*8, b*4, bilinear)       # up from 512, skip 512 -> 256
        self.u2   = Up(b*4, b*4, b*2, bilinear)       # up 256, skip 256 -> 128
        self.u1   = Up(b*2, b*2, b,   bilinear)       # up 128, skip 128 -> 64
        self.u0   = Up(b,   b,   b,   bilinear)       # up 64,  skip 64  -> 64

        self.out_frame = nn.Sequential(
            nn.Conv2d(b, 3, 1),
            nn.Sigmoid()
        )
        self.out_mask = nn.Sequential(
            nn.Conv2d(b, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, warped_fwd, warped_bwd, flow_fwd, flow_bwd, occ_mask=None):
        if occ_mask is None:
            occ_mask = torch.zeros(
                warped_fwd.shape[0], 1, warped_fwd.shape[2], warped_fwd.shape[3],
                device=warped_fwd.device
            )
        x = torch.cat([warped_fwd, warped_bwd, flow_fwd, flow_bwd, occ_mask], dim=1)

        x0 = self.inc(x)
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        xb = self.bot(x3)

        x  = self.u3(xb, x3)
        x  = self.u2(x,  x2)
        x  = self.u1(x,  x1)
        x  = self.u0(x,  x0)

        frame = self.out_frame(x)
        mask  = self.out_mask(x)
        return frame, mask


# ──────────────────────────────────────────────────────
# Full Interpolation Pipeline
# ──────────────────────────────────────────────────────
class FrameInterpolationModel(nn.Module):
    """
    End-to-end frame interpolation:
        1. RAFT computes bidirectional flows
        2. Warp both input frames to alpha
        3. RefinementUNet cleans up artifacts
    RAFT weights are FROZEN; only U-Net is trained.
    """
    def __init__(self, refiner: RefinementUNet):
        super().__init__()
        self.refiner = refiner
        # RAFT loaded separately (large, keep detached)

    def forward(self, warped_fwd, warped_bwd, flow_fwd, flow_bwd, occ_mask=None):
        return self.refiner(warped_fwd, warped_bwd, flow_fwd, flow_bwd, occ_mask)


# ──────────────────────────────────────────────────────
# Lightweight test
# ──────────────────────────────────────────────────────
if __name__ == '__main__':
    net = RefinementUNet(in_channels=11, base_ch=32)
    B, H, W = 2, 128, 128
    wf  = torch.randn(B, 3, H, W)
    wb  = torch.randn(B, 3, H, W)
    ff  = torch.randn(B, 2, H, W)
    fb  = torch.randn(B, 2, H, W)
    out_frame, out_mask = net(wf, wb, ff, fb)
    print('RefinementUNet output frame:', out_frame.shape)
    print('RefinementUNet output mask :', out_mask.shape)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f'Trainable parameters: {params:,}')
