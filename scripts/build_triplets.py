#!/usr/bin/env python3
"""
build_triplets.py
=================
Organise extracted frames into (t0, t_mid, t1) training triplets.

Directory layout expected:
    data/football_clips/frames/<clip_name>/<nnnn>.png

Output:
    data/football_clips/triplets/<clip_name>/<idx>/{0001.png, 0002.png, 0003.png}
    data/football_clips/manifest.json   ← full dataset manifest
    data/football_clips/train.txt       ← train split paths
    data/football_clips/val.txt         ← val split paths

Triplet construction (stride=2):
    Frame index sequence: f0, f1, f2, f3, f4, ...
    Triplet i:  (f_{i*STEP}, f_{i*STEP+STRIDE}, f_{i*STEP+STRIDE*2})
    where t_mid = middle frame = ground truth for interpolation.

Usage:
    python scripts/build_triplets.py [--stride 2] [--step 1] [--val-ratio 0.15]
                                     [--min-frames 10] [--dry-run]
"""
import os, sys, json, argparse, shutil, random
from pathlib import Path
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description="Build triplets from extracted frames")
    p.add_argument("--stride",     type=int,   default=2,
                   help="Gap between t0 and t_mid (default 2 = consecutive pair split)")
    p.add_argument("--step",       type=int,   default=1,
                   help="Sliding window step between triplets (default 1 = dense)")
    p.add_argument("--val-ratio",  type=float, default=0.15,
                   help="Fraction of clips held out for validation (default 0.15)")
    p.add_argument("--min-frames", type=int,   default=10,
                   help="Skip clips with fewer than this many frames")
    p.add_argument("--copy",       action="store_true",
                   help="Copy frames instead of symlinking (slower, portable)")
    p.add_argument("--dry-run",    action="store_true",
                   help="Print what would be done without writing files")
    p.add_argument("--seed",       type=int,   default=42)
    return p.parse_args()

def main():
    args = parse_args()
    random.seed(args.seed)

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    FRAMES_DIR   = PROJECT_ROOT / "data" / "football_clips" / "frames"
    TRIPLETS_DIR = PROJECT_ROOT / "data" / "football_clips" / "triplets"
    MANIFEST     = PROJECT_ROOT / "data" / "football_clips" / "manifest.json"
    TRAIN_TXT    = PROJECT_ROOT / "data" / "football_clips" / "train.txt"
    VAL_TXT      = PROJECT_ROOT / "data" / "football_clips" / "val.txt"

    if not FRAMES_DIR.exists():
        print(f"❌  frames/ not found: {FRAMES_DIR}")
        print("   Run scripts/extract_frames.sh first.")
        sys.exit(1)

    # ── Discover clips ─────────────────────────────────────────
    clip_dirs = sorted([d for d in FRAMES_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(clip_dirs)} clip directories")

    # Filter by min frames
    valid_clips = []
    for clip_dir in clip_dirs:
        frames = sorted(clip_dir.glob("*.png"))
        n = len(frames)
        if n < args.min_frames:
            print(f"  ⚠  SKIP {clip_dir.name}  ({n} frames < {args.min_frames} min)")
        else:
            valid_clips.append((clip_dir, frames))

    print(f"Valid clips : {len(valid_clips)}  (min_frames={args.min_frames})")
    if not valid_clips:
        print("❌  No valid clips found.")
        sys.exit(1)

    # ── Train / val split (by clip, not by triplet) ────────────
    random.shuffle(valid_clips)
    n_val   = max(1, int(len(valid_clips) * args.val_ratio))
    val_set = set(c[0].name for c in valid_clips[:n_val])
    trn_set = set(c[0].name for c in valid_clips[n_val:])
    print(f"Split       : {len(trn_set)} train clips / {len(val_set)} val clips")

    # ── Build triplets ─────────────────────────────────────────
    manifest   = {"stride": args.stride, "step": args.step,
                  "clips": {}, "train": [], "val": []}
    train_paths, val_paths = [], []
    total_triplets = 0

    for clip_dir, frames in tqdm(valid_clips, desc="Building triplets"):
        clip_name = clip_dir.name
        clip_split = "val" if clip_name in val_set else "train"
        out_clip_dir = TRIPLETS_DIR / clip_name
        if not args.dry_run:
            out_clip_dir.mkdir(parents=True, exist_ok=True)

        clip_triplets = []
        # Generate all valid triplet indices
        window = 2 * args.stride  # total span: t0 + stride + stride
        for i in range(0, len(frames) - window, args.step):
            idx_t0  = i
            idx_mid = i + args.stride
            idx_t1  = i + 2 * args.stride

            triplet_dir = out_clip_dir / f"{i:05d}"
            t0_dst  = triplet_dir / "t0.png"
            mid_dst = triplet_dir / "t_mid.png"
            t1_dst  = triplet_dir / "t1.png"

            entry = {
                "clip"  : clip_name,
                "split" : clip_split,
                "t0"    : str(frames[idx_t0]),
                "t_mid" : str(frames[idx_mid]),
                "t1"    : str(frames[idx_t1]),
                "triplet_dir": str(triplet_dir),
            }
            clip_triplets.append(entry)
            manifest[clip_split].append(entry)
            if clip_split == "train":
                train_paths.append(str(triplet_dir))
            else:
                val_paths.append(str(triplet_dir))

            if not args.dry_run and not triplet_dir.exists():
                triplet_dir.mkdir(parents=True, exist_ok=True)
                for src, dst in [(frames[idx_t0],  t0_dst),
                                  (frames[idx_mid], mid_dst),
                                  (frames[idx_t1],  t1_dst)]:
                    if args.copy:
                        shutil.copy2(src, dst)
                    else:
                        try:
                            dst.symlink_to(src.resolve())
                        except FileExistsError:
                            pass

        manifest["clips"][clip_name] = {
            "split": clip_split,
            "n_frames": len(frames),
            "n_triplets": len(clip_triplets),
        }
        total_triplets += len(clip_triplets)

    # ── Write manifest and split files ────────────────────────
    if not args.dry_run:
        with open(MANIFEST, "w") as f:
            json.dump(manifest, f, indent=2)
        with open(TRAIN_TXT, "w") as f:
            f.write("\n".join(train_paths) + "\n")
        with open(VAL_TXT, "w") as f:
            f.write("\n".join(val_paths) + "\n")

    # ── Summary ────────────────────────────────────────────────
    n_train = len(train_paths)
    n_val_t = len(val_paths)
    print("")
    print("=" * 58)
    print(" TRIPLET BUILD SUMMARY")
    print("=" * 58)
    print(f"  Total triplets   : {total_triplets:,}")
    print(f"  Train triplets   : {n_train:,}")
    print(f"  Val   triplets   : {n_val_t:,}")
    print(f"  Stride           : {args.stride}")
    print(f"  Step             : {args.step}")
    if not args.dry_run:
        print(f"  Manifest         : {MANIFEST}")
        print(f"  train.txt        : {TRAIN_TXT}")
        print(f"  val.txt          : {VAL_TXT}")
        print(f"  Triplets dir     : {TRIPLETS_DIR}")
    else:
        print("  DRY RUN — no files written")
    print("=" * 58)
    print("\nNext step:")
    print("  jupyter notebook notebooks/01b_custom_football_dataset.ipynb")

if __name__ == "__main__":
    main()
