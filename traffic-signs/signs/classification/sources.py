"""Readers that turn the classifier sources into crop records.

A record is a dict: {split, code, kind, category, src, box (x1,y1,x2,y2 px) | None, uid, source}
`box=None` means the file already is a crop (local crops). Every other record is cut with the API crop rule.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from ..common import IMG_EXTS
from ..data.taxonomy import Taxonomy

LOG = logging.getLogger("signs.sources")


# ============================================================================ GTSRB
def read_gtsrb_csv(p: Path) -> list[dict]:
    """GT-xxxxx.csv / GT-final_test.csv: Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"""
    with open(p, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if r.get("Filename")]


def _gtsrb_box(r: dict) -> tuple[float, float, float, float]:
    return (float(r["Roi.X1"]), float(r["Roi.Y1"]), float(r["Roi.X2"]) + 1, float(r["Roi.Y2"]) + 1)


def gtsrb_records(root: Path, tax: Taxonomy, val_fraction: float, seed: int, source: str = "gtsrb") -> list[dict]:
    """root = <raw>/gtsrb/extracted (sub-folders train/, test/, test_gt/ from the three official archives).
    Train/val split by TRACK (the 30 frames of one physical sign stay together), per class."""
    recs: list[dict] = []
    rng = random.Random(seed)
    train_csvs = sorted(p for p in (root / "train").rglob("GT-*.csv"))
    if not train_csvs:
        raise FileNotFoundError(f"no GTSRB training GT-*.csv under {root / 'train'}")
    for gt in train_csvs:
        rows = read_gtsrb_csv(gt)
        tracks = sorted({r["Filename"].split("_")[0] for r in rows})
        rng.shuffle(tracks)
        n_val = int(round(len(tracks) * val_fraction)) if len(tracks) > 1 else 0
        n_val = max(1, n_val) if len(tracks) > 1 else 0
        val_tracks = set(tracks[:n_val])
        for r in rows:
            cid = int(r["ClassId"])
            code = tax.gtsrb.get(cid)
            if not code:
                continue
            track = r["Filename"].split("_")[0]
            recs.append({"split": "val" if track in val_tracks else "train", "code": code, "kind": "gtsrb",
                         "category": "", "src": str(gt.parent / r["Filename"]), "box": _gtsrb_box(r),
                         "uid": f"gtsrb_{cid:02d}_{Path(r['Filename']).stem}", "source": source})
    test_gt = sorted((root / "test_gt").rglob("GT-final_test.csv")) or sorted(root.rglob("GT-final_test.csv"))
    if test_gt:
        img_dir = {p.name: p for p in (root / "test").rglob("*.ppm")}
        for r in read_gtsrb_csv(test_gt[0]):
            code = tax.gtsrb.get(int(r["ClassId"]))
            p = img_dir.get(r["Filename"])
            if code and p:
                recs.append({"split": "test", "code": code, "kind": "gtsrb", "category": "", "src": str(p),
                             "box": _gtsrb_box(r), "uid": f"gtsrb_test_{Path(r['Filename']).stem}",
                             "source": source})
    else:
        LOG.warning("GTSRB test GT (GT-final_test.csv) not found - GTSRB has no test split")
    return recs


# ============================================================================ DFG
def dfg_records(root: Path, tax: Taxonomy, val_fraction: float, seed: int, unmapped: str = "exclude",
                min_px: float = 12, source: str = "dfg") -> tuple[list[dict], Counter]:
    """root = <raw>/dfg/extracted. COCO json train.json / test.json, images JPEGImages/<file_name>."""
    recs, skipped = [], Counter()
    rng = random.Random(seed + 7)
    imgs = {p.name: p for p in root.rglob("*.jpg")}
    for js, split0 in (("train.json", "train"), ("test.json", "test")):
        f = next(iter(sorted(root.rglob(js))), None)
        if f is None:
            LOG.warning("DFG %s not found", js)
            continue
        d = json.loads(f.read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        ims = {i["id"]: i for i in d["images"]}
        val_ids = set()
        if split0 == "train":
            ids = sorted(ims)
            rng.shuffle(ids)
            val_ids = set(ids[:int(len(ids) * val_fraction)])
        for a in d["annotations"]:
            if a.get("ignore") or a.get("iscrowd"):
                skipped["ignore/difficult"] += 1
                continue
            name = cats.get(a["category_id"], "")
            code = tax.dfg.get(name) or (tax.unknown if unmapped == "unknown_sign" else None)
            if not code:
                skipped[f"unmapped {name}"] += 1
                continue
            x, y, w, h = a["bbox"]
            if min(w, h) < min_px:
                skipped["too small"] += 1
                continue
            im = ims[a["image_id"]]
            p = imgs.get(im["file_name"])
            if p is None:
                skipped["image missing"] += 1
                continue
            split = "val" if a["image_id"] in val_ids else split0
            recs.append({"split": split, "code": code, "kind": "dfg", "category": name, "src": str(p),
                         "box": (x, y, x + w, y + h), "uid": f"dfg_{split0}_{a['id']}", "source": source})
    return recs, skipped


# ============================================================================ local crops
def local_records(root: Path, tax: Taxonomy, scfg: dict, seed: int, source: str = "local_crops"
                  ) -> tuple[list[dict], dict]:
    """<root>/<folder>/*.jpg -> code via taxonomy mappings.local. Full frames (max side > max_side_px) and
    tiny folders are excluded; split by groups of 50 frame numbers so consecutive frames never straddle splits."""
    report: dict = {"skipped_full_frames": Counter(), "excluded_folders": {}, "used": Counter()}
    if not root.is_dir():
        report["error"] = f"{root} not found"
        return [], report
    max_side = int(scfg.get("max_side_px", 400))
    by_code: dict[str, list[Path]] = defaultdict(list)
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name not in tax.local:
            report["excluded_folders"][d.name] = "not in taxonomy mappings.local"
            continue
        code = tax.local[d.name]
        if code is None:
            report["excluded_folders"][d.name] = "mapped to null (ignored)"
            continue
        if code == "speed_limit_unknown" and not scfg.get("include_speed_limit_unknown", False):
            report["excluded_folders"][d.name] = "speed_limit_unknown excluded (include_speed_limit_unknown=false)"
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            try:
                with Image.open(p) as im:
                    size = im.size
            except Exception:  # noqa: BLE001
                continue
            if max(size) > max_side:
                report["skipped_full_frames"][d.name] += 1
                continue
            by_code[code].append(p)
    ratios = scfg.get("split", {"train": 0.7, "val": 0.15, "test": 0.15})
    rng = random.Random(seed + 11)
    recs = []
    for code, files in sorted(by_code.items()):
        if len(files) < int(scfg.get("min_count", 20)):
            report["excluded_folders"][code] = f"only {len(files)} usable crops < min_count"
            continue
        groups: dict[str, list[Path]] = defaultdict(list)
        for p in files:
            m = re.findall(r"\d+", p.stem)
            groups[f"{p.parent.name}:{int(m[0]) // 50 if m else p.stem}"].append(p)
        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(files)
        fill = {"train": 0, "val": 0, "test": 0}
        for k in keys:
            s = min(fill, key=lambda x: (fill[x] / n - ratios[x], list(fill).index(x)))
            for p in groups[k]:
                recs.append({"split": s, "code": code, "kind": "local", "category": p.parent.name, "src": str(p),
                             "box": None, "uid": f"local_{p.parent.name}_{p.stem}", "source": source})
            fill[s] += len(groups[k])
        report["used"][code] = n
    report = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in report.items()}
    return recs, report
