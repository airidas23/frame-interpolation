
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from torchvision import transforms
import random


class Vimeo90kTripletDataset(Dataset):
    """
    Vimeo-90K Triplet dataset for frame interpolation.
    Directory structure:
        vimeo_triplet/
            sequences/
                00001/0001/ im1.png  im2.png  im3.png
            tri_trainlist.txt  (or tri_testlist.txt)
    im1.png = t0, im2.png = t0.5 (GT), im3.png = t1
    """
    def __init__(self, root, split='train', crop_size=(256, 256),
                 flip=True, time_reverse=True, color_jitter=True):
        self.root = Path(root)
        self.crop_size = crop_size
        self.flip = flip
        self.time_reverse = time_reverse
        self.split = split

        list_file = self.root / (f'tri_{split}list.txt')
        with open(list_file) as f:
            self.samples = [l.strip() for l in f if l.strip()]

        self.color_jitter = transforms.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02
        ) if color_jitter else None

    def __len__(self):
        return len(self.samples)

    def _read_img(self, path):
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img  # [H, W, 3] uint8

    def _augment(self, imgs):
        h, w = imgs[0].shape[:2]
        ch, cw = self.crop_size
        # Random crop
        y0 = random.randint(0, h - ch) if h > ch else 0
        x0 = random.randint(0, w - cw) if w > cw else 0
        imgs = [img[y0:y0+ch, x0:x0+cw] for img in imgs]
        # Random horizontal flip
        if self.flip and random.random() > 0.5:
            imgs = [img[:, ::-1].copy() for img in imgs]
        # Random time reversal
        if self.time_reverse and random.random() > 0.5:
            imgs = [imgs[2], imgs[1], imgs[0]]
        return imgs

    def _to_tensor(self, img):
        t = torch.from_numpy(img.astype(np.float32) / 255.0)
        return t.permute(2, 0, 1)  # [3, H, W]

    def __getitem__(self, idx):
        seq_path = self.root / 'sequences' / self.samples[idx]
        im1 = self._read_img(seq_path / 'im1.png')
        im2 = self._read_img(seq_path / 'im2.png')
        im3 = self._read_img(seq_path / 'im3.png')

        if self.split == 'train':
            im1, im2, im3 = self._augment([im1, im2, im3])

        t0, gt, t1 = self._to_tensor(im1), self._to_tensor(im2), self._to_tensor(im3)

        if self.color_jitter and self.split == 'train':
            # Apply same jitter to all frames
            seed = random.randint(0, 99999)
            for t in [t0, gt, t1]:
                random.seed(seed); torch.manual_seed(seed)
        return {'t0': t0, 'gt': gt, 't1': t1}


class VideoFrameDataset(Dataset):
    """
    Custom dataset from extracted video frames.
    Expects folder with frames named: frame_000001.png, frame_000002.png ...
    Returns consecutive triplets.
    """
    def __init__(self, frames_dir, crop_size=(256, 256), split='train', stride=1):
        self.frames_dir = Path(frames_dir)
        self.crop_size = crop_size
        self.split = split
        self.frames = sorted(self.frames_dir.glob('*.png')) +                       sorted(self.frames_dir.glob('*.jpg'))
        # Create triplet indices with stride
        self.triplets = [
            (i, i+stride, i+2*stride)
            for i in range(0, len(self.frames) - 2*stride, stride)
        ]

    def __len__(self):
        return len(self.triplets)

    def _read(self, path):
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _to_tensor(self, img):
        t = torch.from_numpy(img.astype(np.float32) / 255.0)
        return t.permute(2, 0, 1)

    def __getitem__(self, idx):
        i0, i1, i2 = self.triplets[idx]
        im0 = self._read(self.frames[i0])
        im1 = self._read(self.frames[i1])
        im2 = self._read(self.frames[i2])
        h, w = im0.shape[:2]
        ch, cw = self.crop_size
        if self.split == 'train':
            y0 = random.randint(0, max(0, h-ch))
            x0 = random.randint(0, max(0, w-cw))
            im0 = im0[y0:y0+ch, x0:x0+cw]
            im1 = im1[y0:y0+ch, x0:x0+cw]
            im2 = im2[y0:y0+ch, x0:x0+cw]
        return {'t0': self._to_tensor(im0),
                'gt': self._to_tensor(im1),
                't1': self._to_tensor(im2)}


def extract_frames_from_video(video_path, output_dir, fps=None, max_frames=None):
    """
    Extract frames from video file using OpenCV.
    Args:
        video_path: path to video file
        output_dir: directory to save frames
        fps: target fps (None = original)
        max_frames: cap total frames extracted
    Returns:
        list of saved frame paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, round(orig_fps / fps)) if fps else 1
    saved, frame_idx = [], 0
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % frame_interval == 0:
            out_path = output_dir / f'frame_{frame_idx:06d}.png'
            cv2.imwrite(str(out_path), frame)
            saved.append(str(out_path))
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
        i += 1
    cap.release()
    return saved
