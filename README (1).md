# 🎬 Sports Video Frame Interpolation
### Optical Flow · Warping · Generative Refinement

> Generate photorealistic intermediate frames between two video frames —
> enabling smooth **2× / 4× slow motion** from standard 30 FPS football footage.

---

## 🏗️ Architecture Overview

```
        Iₜ ──────────────────────────────────────────────────────┐
         │                                                         │
         │  ┌──────────┐   Fₜ→ₜ₊₁    ┌──────────┐               │
         └─►│          │─────────────►│  Bilinear │──► Wf         │
            │   RAFT   │              │  Warping  │               ▼
         ┌─►│  (flow)  │─────────────►│           │──► Wb  ┌────────────┐
         │  └──────────┘   Fₜ₊₁→ₜ   └──────────┘         │            │
        Iₜ₊₁                              │ occ_mask ─────►│ Refinement │──► Î(t+α)
                                           │                │   U-Net    │
                                           └────────────────│            │
                                                            └────────────┘
                                                              ▲
                                                   Perceptual + SSIM + L1 Loss
                                                   (+ GAN adversarial, NB04)
```

### Two-Stage Pipeline
| Stage | Module | Purpose |
|-------|--------|---------|
| **Flow** | RAFT (torchvision) | Bidirectional dense optical flow |
| **Warp** | Bilinear grid_sample | Forward-warp both frames to time α |
| **Occlusion** | Forward-backward consistency | Detect dis-occluded regions |
| **Refine** | U-Net CNN | Correct artefacts, fill occlusions |
| **Generative** | U-Net + PatchGAN | Sharper textures via adversarial training |

---

## 📓 Notebooks

| # | Notebook | Description | Key Output |
|---|----------|-------------|------------|
| 0 | `00_setup_and_sanity.ipynb` | Environment, GPU check, first warp | Baseline artefact visualisation |
| 1 | `01_data_pipeline.ipynb` | Vimeo-90K / synthetic DataLoader | Augmented triplet batches |
| 2 | `02_optical_flow_baseline.ipynb` | RAFT flow + bidir warp | Flow colour maps, warp errors |
| 3 | `03_interpolation_model.ipynb` | RefinementUNet training | `refiner_best.pth` |
| 4 | `04_generative_frame_synthesis_refiner.ipynb` | + PatchGAN + LPIPS | `generative_refiner_best.pth` |
| 5 | `05_evaluation_and_failure_cases.ipynb` | PSNR/SSIM/LPIPS benchmark + failure zoo | `benchmark_results.csv` |
| 6 | `06_demo_football.ipynb` | 2× / 4× slow-motion demo + GIF | MP4 videos + comparison GIF |

---

## ⚡ Quick Start

### 1 · Install
```bash
git clone <repo>
cd frame_interpolation
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# GPU (recommended):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2 · Sanity Check
```bash
jupyter notebook notebooks/00_setup_and_sanity.ipynb
```

### 3 · Data
**Option A — Vimeo-90K** (recommended):
```bash
mkdir -p data && cd data
wget http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip
unzip vimeo_triplet.zip
# Expected: data/vimeo_triplet/sequences/ + tri_trainlist.txt / tri_testlist.txt
```
**Option B — Synthetic** (auto-generated, no download needed): 
Leave `VIMEO_ROOT` pointing to a non-existent path — all notebooks fall back automatically.

### 4 · Train
Run notebooks **in order**: NB01 → NB02 → NB03 → NB04 
Checkpoints saved to `checkpoints/`.

### 5 · Demo
```bash
# Put your football clip here:
cp my_clip.mp4 data/football_clips/
# Then open NB06 and set VIDEO_PATH
jupyter notebook notebooks/06_demo_football.ipynb
```

---

## 🔬 Methods & Losses

### RefinementUNet (NB03)

| Loss | Weight | Purpose |
|------|--------|---------|
| Charbonnier (L1-like) | 1.0 | Pixel fidelity, robust to outliers |
| SSIM | 0.3 | Structural similarity |
| VGG Perceptual | 0.05 | Texture & feature realism |

### Generative Refiner (NB04)
Adds on top of NB03 weights:

| Loss | Weight | Purpose |
|------|--------|---------|
| Charbonnier | 1.0 | Pixel fidelity |
| SSIM | 0.3 | Structural similarity |
| LPIPS | 0.1 | Learned perceptual similarity |
| Adversarial (PatchGAN) | 0.01 | Sharpness, texture realism |

---

## 📊 Benchmark Results

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Runtime |
|--------|--------|--------|---------|----------|
| Frame Blending | baseline | baseline | — | ~1 ms |
| Flow + Warp (RAFT) | +Δ₁ dB | +Δ₁ | — | ~80 ms |
| + RefinementUNet | +Δ₂ dB | +Δ₂ | +Δ₂ | ~95 ms |
| + Generative Refiner | +Δ₃ dB | +Δ₃ | **best** | ~100 ms |

> Exact numbers populated after training — see `outputs/nb05/benchmark_results.csv`.

---

## ⚠️ Known Failure Modes

| Failure | Root Cause | Symptom |
|---------|-----------|----------|
| Fast motion (>40px/frame) | RAFT flow error | Ghosting / double contour |
| Occlusion crossing | F-B consistency miss | Colour bleed at boundary |
| Thin structures | Sub-pixel flow needed | Net / post disappears |
| Camera pan/zoom | Global motion dominates | Smearing |
| Pre-existing motion blur | PSF unknown | Amplified blur |

See full **Failure Zoo** in NB05.

---

## 📁 Project Structure

```
frame_interpolation/
├── notebooks/
│   ├── 00_setup_and_sanity.ipynb
│   ├── 01_data_pipeline.ipynb
│   ├── 02_optical_flow_baseline.ipynb
│   ├── 03_interpolation_model.ipynb
│   ├── 04_generative_frame_synthesis_refiner.ipynb
│   ├── 05_evaluation_and_failure_cases.ipynb
│   └── 06_demo_football.ipynb
├── src/
│   ├── flow_utils.py       # RAFT loader, flow colour visualisation
│   ├── warp_utils.py       # Bilinear warping, bidirectional blend
│   ├── models.py           # RefinementUNet, PatchGAN discriminator
│   ├── losses.py           # Charbonnier, SSIM, Perceptual, LPIPS, GAN
│   ├── metrics.py          # PSNR, SSIM evaluation
│   ├── dataset.py          # Vimeo-90K DataLoader, frame extraction
│   └── __init__.py
├── data/
│   └── vimeo_triplet/      # Download separately
├── checkpoints/            # Saved .pth files after training
├── outputs/
│   ├── nb05/               # Benchmark CSVs + failure zoo PNG
│   └── nb06/               # Demo MP4s + comparison GIF
├── assets/
├── requirements.txt
└── README.md
```

---

## 🗂️ `src/` Module Reference

| File | Key Exports |
|------|-------------|
| `flow_utils.py` | `load_raft()`, `flow_to_color()` |
| `warp_utils.py` | `warp_frame()`, `interpolate_with_flow()` |
| `models.py` | `RefinementUNet`, `PatchGANDiscriminator` |
| `losses.py` | `CharbonnierLoss`, `SSIMLoss`, `PerceptualLoss`, `GANLoss` |
| `metrics.py` | `psnr()`, `ssim()` |
| `dataset.py` | `Vimeo90kTripletDataset`, `extract_frames_from_video()` |

---

## 🚀 Possible Extensions

- **Multi-scale flow** — coarse-to-fine warp at multiple resolutions
- **Temporal consistency loss** — penalise flicker across consecutive interpolated frames
- **4D flow** — estimate flow directly at sub-integer time steps
- **Diffusion refiner** — replace U-Net with a small denoising diffusion model for highest quality
- **Real-time optimisation** — quantise model + TensorRT export for live broadcast use
- **Audio sync** — time-stretch audio to match 2×/4× video

---

## 📄 References

1. Teed & Deng — *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow* (ECCV 2020)
2. Niklaus et al. — *Video Frame Interpolation via Adaptive Separable Convolution* (ICCV 2017)
3. Huang et al. — *RIFE: Real-Time Intermediate Flow Estimation* (ECCV 2022)
4. Isola et al. — *Image-to-Image Translation with Conditional Adversarial Networks* (CVPR 2017)
5. Zhang et al. — *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric / LPIPS* (CVPR 2018)
