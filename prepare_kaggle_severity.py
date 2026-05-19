"""
Inspect downloaded Kaggle datasets and organize into:
  pothole_severity/
    train/ minor/ moderate/ severe/
    valid/ minor/ moderate/ severe/

Handles multiple dataset structures automatically.
"""
import os
import shutil
import argparse
from pathlib import Path
from typing import Optional, List, Dict
import random

random.seed(42)
SPLIT = 0.85  # 85% train, 15% valid

# Keyword maps to normalize class names → minor / moderate / severe
SEVERITY_MAP = {
    "minor":    "minor",
    "low":      "minor",
    "slight":   "minor",
    "small":    "minor",
    "moderate": "moderate",
    "medium":   "medium",   # resolved below
    "mid":      "moderate",
    "normal":   "moderate",
    "severe":   "severe",
    "high":     "severe",
    "critical": "severe",
    "bad":      "severe",
    "large":    "severe",
    "heavy":    "severe",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def normalize_severity(name: str) -> Optional[str]:
    name = name.lower().strip()
    for key, val in SEVERITY_MAP.items():
        if key in name:
            return "moderate" if val == "medium" else val
    return None

def collect_images(raw_dir: Path) -> Dict[str, List[Path]]:
    """Walk all subdirs and collect images by severity label."""
    buckets: dict[str, list[Path]] = {"minor": [], "moderate": [], "severe": []}

    for img_path in raw_dir.rglob("*"):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        # Try to infer severity from parent folder name
        for parent in img_path.parents:
            sev = normalize_severity(parent.name)
            if sev:
                buckets[sev].append(img_path)
                break

    return buckets

def copy_split(images: List[Path], out_dir: Path, label: str):
    random.shuffle(images)
    split_idx = int(len(images) * SPLIT)
    splits = {"train": images[:split_idx], "valid": images[split_idx:]}
    for split, imgs in splits.items():
        dest = out_dir / split / label
        dest.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(imgs):
            shutil.copy(img, dest / f"{label}_{i:06d}{img.suffix}")
    return len(images)

def main(raw: str, out: str):
    raw_dir = Path(raw)
    out_dir = Path(out)

    print(f"Scanning {raw_dir} for severity-labeled images...")
    buckets = collect_images(raw_dir)

    for sev, imgs in buckets.items():
        print(f"  {sev}: {len(imgs)} images found")

    total = sum(len(v) for v in buckets.values())
    if total == 0:
        print("\nERROR: No labeled images found. Check dataset folder structure.")
        print("Expected subfolders named: minor/low/slight, moderate/medium, severe/high/bad")
        return

    print(f"\nOrganizing {total} images into {out_dir}...")
    for sev, imgs in buckets.items():
        if not imgs:
            print(f"  WARNING: no images for class '{sev}' — skipping")
            continue
        n = copy_split(imgs, out_dir, sev)
        print(f"  {sev}: {int(n*SPLIT)} train / {n - int(n*SPLIT)} valid")

    print(f"\nDataset ready at: {out_dir}")
    print("Run: python train_pothole_classifier.py --data", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="Path to raw downloaded datasets")
    parser.add_argument("--out", required=True, help="Output path for organized dataset")
    args = parser.parse_args()
    main(args.raw, args.out)
