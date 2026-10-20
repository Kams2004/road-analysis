"""
Organize downloaded Kaggle datasets into:
  pothole_severity/
    train/ minor/ moderate/ severe/
    valid/ minor/ moderate/ severe/

Handles:
  - Folder-name based severity (minor/moderate/severe in path)
  - idanbaru dataset: YOLO bbox area → severity proxy
  - gracehephzibahm: Scene-based, treated as moderate (unlabeled)
  - iit_goa: folder structure inspection
"""
import shutil
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, List, Dict

random.seed(42)
SPLIT   = 0.85
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEVERITY_KEYWORDS: Dict[str, str] = {
    "minor":    "minor",   "low":      "minor",
    "slight":   "minor",   "small":    "minor",
    "moderate": "moderate","medium":   "moderate",
    "mid":      "moderate","normal":   "moderate",
    "severe":   "severe",  "high":     "severe",
    "critical": "severe",  "bad":      "severe",
    "large":    "severe",  "heavy":    "severe",
    "good":     "minor",   # some datasets use 'good road' = no/minor damage
}

def keyword_severity(name: str) -> Optional[str]:
    name = name.lower()
    for kw, sev in SEVERITY_KEYWORDS.items():
        if kw in name:
            return sev
    return None

def bbox_area_to_severity(area_ratio: float) -> str:
    """Map normalized bbox area to severity class."""
    if area_ratio < 0.01:
        return "minor"
    elif area_ratio < 0.04:
        return "moderate"
    else:
        return "severe"

def collect_by_keywords(raw_dir: Path) -> Dict[str, List[Path]]:
    """Collect images where a parent folder name contains a severity keyword."""
    buckets: Dict[str, List[Path]] = {"minor": [], "moderate": [], "severe": []}
    for img in raw_dir.rglob("*"):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        for parent in img.parents:
            sev = keyword_severity(parent.name)
            if sev:
                buckets[sev].append(img)
                break
    return buckets

def collect_idanbaru(dataset_dir: Path) -> Dict[str, List[Path]]:
    """
    idanbaru dataset: images + YOLO .txt labels.
    Use bbox area as severity proxy.
    """
    buckets: Dict[str, List[Path]] = {"minor": [], "moderate": [], "severe": []}
    for img in dataset_dir.rglob("*"):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        label = img.with_suffix(".txt")
        if not label.exists():
            # no label → treat as moderate
            buckets["moderate"].append(img)
            continue
        lines = label.read_text().strip().splitlines()
        if not lines:
            buckets["moderate"].append(img)
            continue
        # Use largest bbox area
        max_area = 0.0
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                max_area = max(max_area, w * h)
        buckets[bbox_area_to_severity(max_area)].append(img)
    return buckets

def collect_iit_goa(dataset_dir: Path) -> Dict[str, List[Path]]:
    """
    IIT Goa dataset: check for XML annotations with bounding boxes,
    fall back to keyword matching on folder names.
    """
    buckets: Dict[str, List[Path]] = {"minor": [], "moderate": [], "severe": []}
    for img in dataset_dir.rglob("*"):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        # Try XML annotation
        xml = img.with_suffix(".xml")
        if xml.exists():
            try:
                tree = ET.parse(xml)
                root = tree.getroot()
                size = root.find("size")
                iw = int(size.find("width").text)
                ih = int(size.find("height").text)
                max_area = 0.0
                for obj in root.findall("object"):
                    bb = obj.find("bndbox")
                    w = int(bb.find("xmax").text) - int(bb.find("xmin").text)
                    h = int(bb.find("ymax").text) - int(bb.find("ymin").text)
                    max_area = max(max_area, (w * h) / (iw * ih + 1e-6))
                buckets[bbox_area_to_severity(max_area)].append(img)
                continue
            except Exception:
                pass
        # Fall back to keyword in path
        for parent in img.parents:
            sev = keyword_severity(parent.name)
            if sev:
                buckets[sev].append(img)
                break
        else:
            buckets["moderate"].append(img)
    return buckets

def merge(a: Dict[str, List[Path]], b: Dict[str, List[Path]]) -> Dict[str, List[Path]]:
    return {k: a[k] + b[k] for k in a}

def copy_split(images: List[Path], out_dir: Path, label: str) -> int:
    random.shuffle(images)
    n = len(images)
    splits = {"train": images[:int(n * SPLIT)], "valid": images[int(n * SPLIT):]}
    for split, imgs in splits.items():
        dest = out_dir / split / label
        dest.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(imgs):
            shutil.copy(img, dest / f"{label}_{i:06d}{img.suffix}")
    return n

def main(raw: str, out: str):
    raw_dir = Path(raw)
    out_dir = Path(out)

    print(f"Scanning {raw_dir}...")
    print("Subdirectories found:")
    for d in sorted(raw_dir.iterdir()):
        print(f"  {d.name}")

    # Collect from each dataset
    buckets: Dict[str, List[Path]] = {"minor": [], "moderate": [], "severe": []}

    severity_cls = raw_dir / "severity_cls"
    iit_goa      = raw_dir / "iit_goa"
    annotated    = raw_dir / "annotated_severity"

    if severity_cls.exists():
        print("\nProcessing severity_cls (keyword-based)...")
        b = collect_by_keywords(severity_cls)
        # gracehephzibahm has Scene 1/2 with no severity labels → moderate
        total_kw = sum(len(v) for v in b.values())
        if total_kw == 0:
            print("  No keyword labels found, assigning all to 'moderate'")
            for img in severity_cls.rglob("*"):
                if img.suffix.lower() in IMG_EXTS:
                    b["moderate"].append(img)
        for k, v in b.items():
            print(f"  {k}: {len(v)}")
        buckets = merge(buckets, b)

    if iit_goa.exists():
        print("\nProcessing iit_goa (XML/keyword-based)...")
        b = collect_iit_goa(iit_goa)
        for k, v in b.items():
            print(f"  {k}: {len(v)}")
        buckets = merge(buckets, b)

    if annotated.exists():
        print("\nProcessing annotated_severity (YOLO bbox area)...")
        b = collect_idanbaru(annotated)
        for k, v in b.items():
            print(f"  {k}: {len(v)}")
        buckets = merge(buckets, b)

    total = sum(len(v) for v in buckets.values())
    if total == 0:
        print("\nERROR: No images found in any dataset folder.")
        return

    print(f"\nTotal: {total} images → organizing into {out_dir}")
    for sev, imgs in buckets.items():
        if not imgs:
            print(f"  WARNING: 0 images for '{sev}'")
            continue
        n = copy_split(imgs, out_dir, sev)
        print(f"  {sev}: {int(n*SPLIT)} train / {n - int(n*SPLIT)} valid")

    print(f"\nDataset ready at: {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    main(args.raw, args.out)
