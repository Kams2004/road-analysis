"""Stage verify_convert - verify integrity, de-duplicate, convert to YOLO, group-aware stratified split.

Output (<dataset_dir>):
  images/{train,val,test}/<uid>.jpg   labels/{train,val,test}/<uid>.txt   (class 0 = pothole, empty = background)
  spare_negatives/{train,val,test}/<uid>.jpg  background images not used by the detector (used for classifier crops)
  data.yaml  manifest.csv  report.json  report.md
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageFile

from ..common import IMG_EXTS, SPLITS, fmt_dur, path, write_json_atomic
from ..common.notify import Notifier

LOG = logging.getLogger("pothole.convert")
ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 200_000_000

BOX_BUCKETS = [0, 8, 16, 32, 64, 128, 256, 10_000]  # sqrt(area) in px at detector imgsz


@dataclass
class Record:
    source: str
    src: str                       # absolute path of the original image
    boxes: list = field(default_factory=list)   # [(fmt, a, b, c, d)] fmt: "px_tl" (x,y,w,h px) | "norm_c" (cx,cy,w,h)
    role: str = "neg"              # "pos" | "neg"
    group: str = ""
    note: str = ""


# ============================================================================ source adapters
def _stem_key(p: str) -> str:
    return Path(p).stem.upper()


def _read_box_csv(p: Path) -> dict[str, list[tuple]]:
    """Read a box CSV. Accepts image_id|image|filename + (x,y,w,h) or (xmin,ymin,xmax,ymax)."""
    out: dict[str, list[tuple]] = defaultdict(list)
    with open(p, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = {c.lower().strip(): c for c in rd.fieldnames or []}
        idc = next((cols[c] for c in ("image_id", "image", "filename", "file", "name", "img") if c in cols), None)
        if idc is None:
            raise ValueError(f"{p.name}: no image id column in {list(cols)}")
        if all(c in cols for c in ("x", "y", "w", "h")):
            kind = "xywh"
        elif all(c in cols for c in ("xmin", "ymin", "xmax", "ymax")):
            kind = "xyxy"
        elif all(c in cols for c in ("x", "y", "width", "height")):
            kind = "xywh2"
        else:
            raise ValueError(f"{p.name}: unknown box columns {list(cols)}")
        for row in rd:
            try:
                if kind == "xywh":
                    x, y, w, h = (float(row[cols[c]]) for c in ("x", "y", "w", "h"))
                elif kind == "xywh2":
                    x, y, w, h = (float(row[cols[c]]) for c in ("x", "y", "width", "height"))
                else:
                    x0, y0, x1, y1 = (float(row[cols[c]]) for c in ("xmin", "ymin", "xmax", "ymax"))
                    x, y, w, h = x0, y0, x1 - x0, y1 - y0
            except (ValueError, TypeError, KeyError):
                continue
            out[_stem_key(row[idc])].append((x, y, w, h))
    return out


def parse_nienaber_txt(p: Path) -> dict[str, list[tuple]]:
    """Lines: '<path with spaces> <n> x y w h [x y w h ...]' (pixels, top-left)."""
    out: dict[str, list[tuple]] = defaultdict(list)
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        toks = line.strip().split()
        if len(toks) < 2:
            continue
        for i in range(1, len(toks)):
            if not re.fullmatch(r"\d+", toks[i]):
                continue
            n = int(toks[i])
            rest = toks[i + 1:]
            if len(rest) == 4 * n and all(re.fullmatch(r"-?\d+(\.\d+)?", t) for t in rest):
                name = " ".join(toks[:i])
                vals = [float(t) for t in rest]
                key = _stem_key(name)
                out.setdefault(key, [])
                for j in range(n):
                    out[key].append(tuple(vals[4 * j: 4 * j + 4]))
                break
    return out


def detect_xy_convention(boxes: list[tuple], img_w: int, img_h: int) -> str:
    """'tl' if x,y is the top-left corner, 'center' if it is the box centre."""
    over_tl = sum(1 for x, y, w, h in boxes if x + w > img_w * 1.01 or y + h > img_h * 1.01)
    neg_c = sum(1 for x, y, w, h in boxes if x - w / 2 < -0.01 * img_w or y - h / 2 < -0.01 * img_h)
    return "center" if over_tl > neg_c else "tl"


def _group(source: str, stem: str, size: int, regex: str | None = None) -> str:
    """Leakage group of an image. `group_regex` (source config) wins when it matches the stem: its first
    capture group (or the whole match) is the group, e.g. '^(.+?__[zn]\\d+)__t\\d+' = video + zone for the
    Cameroon frames of model-training/pothole-dataset. Otherwise consecutive numbers are grouped by `size`."""
    if regex:
        mm = re.match(regex, stem)
        if mm:
            return f"{source}:{mm.group(1) if mm.groups() else mm.group(0)}"
    m = re.findall(r"\d+", stem)
    if m and size > 1:
        return f"{source}:{int(m[-1]) // size}"
    return f"{source}:{stem}"


def _images_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS and p.is_file()
                  and not p.name.startswith("."))


def adapt_nienaber(name: str, root: Path, scfg: dict, rejects: list) -> list[Record]:
    ann: dict[str, list[tuple]] = defaultdict(list)
    for c in sorted(root.rglob("*.csv")):
        try:
            for k, v in _read_box_csv(c).items():
                ann[k].extend(v)
            LOG.info("%s: read boxes from %s", name, c.name)
        except ValueError as e:
            LOG.warning("%s: ignoring %s (%s)", name, c.name, e)
    for t in sorted(root.rglob("*.txt")):
        if "annot" in t.name.lower():
            for k, v in parse_nienaber_txt(t).items():
                ann[k].extend(v)
            LOG.info("%s: read boxes from %s", name, t.name)
    ann = {k: list(dict.fromkeys(v)) for k, v in ann.items()}  # drop exact duplicate boxes (csv + txt)
    imgs = _images_under(root)
    # coordinate convention check on a sample image
    conv = "tl"
    sample = next((p for p in imgs if ann.get(_stem_key(p.name))), None)
    if sample is not None:
        with Image.open(sample) as im:
            W, H = im.size
        allb = [b for v in ann.values() for b in v]
        conv = detect_xy_convention(allb, W, H)
    LOG.info("%s: %d images, %d annotated ids, xy convention=%s", name, len(imgs), len(ann), conv)
    gs = int(scfg.get("group_size", 1))
    seen = set()
    recs = []
    for p in imgs:
        key = _stem_key(p.name)
        rel = str(p.relative_to(root)).lower()
        boxes = ann.get(key, [])
        seen.add(key)
        if conv == "center":
            boxes = [(x - w / 2, y - h / 2, w, h) for x, y, w, h in boxes]
        r = Record(name, str(p), [("px_tl", *b) for b in boxes], "pos" if boxes else "neg", _group(name, p.stem, gs, scfg.get("group_regex")))
        if not boxes:
            if "positive" in rel:
                rejects.append({"source": name, "file": str(p), "reason": "positive-folder image without annotation"})
                continue
            if "test" in rel and "negative" not in rel and not scfg.get("test_unlabeled_as_negative", False):
                rejects.append({"source": name, "file": str(p), "reason": "unlabelled test image (ambiguous)"})
                continue
        elif "negative" in rel:
            r.note = "boxes found for negative-folder image"
        recs.append(r)
    missing = sorted(set(ann) - seen)
    for k in missing:
        rejects.append({"source": name, "file": k, "reason": "annotation without image"})
    return recs


def _yolo_class_filter(root: Path) -> set[int] | None:
    """Return class ids whose name contains 'pothole' from any data.yaml, or None (= all classes)."""
    for y in root.rglob("*.yaml"):
        try:
            d = yaml.safe_load(y.read_text())
            names = d.get("names")
            if isinstance(names, list):
                names = dict(enumerate(names))
            if isinstance(names, dict):
                ids = {int(k) for k, v in names.items() if "pothole" in str(v).lower()}
                if ids and len(ids) < len(names):
                    return ids
                return None
        except Exception:  # noqa: BLE001
            continue
    return None


def adapt_yolo_dirs(name: str, root: Path, scfg: dict, rejects: list) -> list[Record]:
    keep = _yolo_class_filter(root)
    gs = int(scfg.get("group_size", 1))
    recs = []
    img_dirs = sorted(d for d in root.rglob("images") if d.is_dir())
    for idir in img_dirs:
        ldir = idir.parent / "labels"
        img_stems = set()
        for p in _images_under(idir):
            img_stems.add(p.stem)
            lab = ldir / (p.relative_to(idir).with_suffix(".txt"))
            boxes = []
            bad = False
            if lab.exists():
                for ln in lab.read_text(encoding="utf-8", errors="replace").splitlines():
                    t = ln.split()
                    if not t:
                        continue
                    try:
                        c = int(float(t[0]))
                        vals = [float(v) for v in t[1:5]]
                    except ValueError:
                        bad = True
                        continue
                    if len(t) > 5 and len(t) % 2 == 1:  # polygon -> bbox
                        pts = np.array([float(v) for v in t[1:]]).reshape(-1, 2)
                        x0, y0 = pts.min(0)
                        x1, y1 = pts.max(0)
                        vals = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                    if len(vals) != 4:
                        bad = True
                        continue
                    if keep is None or c in keep:
                        boxes.append(("norm_c", *vals))
            if bad and not boxes:
                rejects.append({"source": name, "file": str(p), "reason": "unparseable label file"})
                continue
            split_hint = idir.parent.name
            recs.append(Record(name, str(p), boxes, "pos" if boxes else "neg",
                               _group(name, p.stem, gs, scfg.get("group_regex")), note=f"orig_split={split_hint}"))
        if ldir.is_dir():
            orphans = [lp for lp in ldir.glob("*.txt") if lp.stem not in img_stems]
            for lp in orphans:
                rejects.append({"source": name, "file": str(lp), "reason": "label without image"})
    return recs


def adapt_coco(name: str, root: Path, scfg: dict, rejects: list) -> list[Record]:
    gs = int(scfg.get("group_size", 1))
    by_name = {p.name: p for p in _images_under(root)}
    recs, used = [], set()
    for js in sorted(root.rglob("*.json")):
        try:
            d = json.loads(js.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(d, dict) or not {"images", "annotations"} <= set(d):
            continue
        cats = {c["id"]: c.get("name", "") for c in d.get("categories", [])}
        keep = {k for k, v in cats.items() if "pothole" in v.lower()} or set(cats)
        anns = defaultdict(list)
        for a in d["annotations"]:
            if a.get("category_id") in keep and a.get("bbox"):
                anns[a["image_id"]].append(("px_tl", *map(float, a["bbox"][:4])))
        for im in d["images"]:
            p = by_name.get(Path(im["file_name"]).name)
            if p is None:
                rejects.append({"source": name, "file": im["file_name"], "reason": "annotation without image"})
                continue
            used.add(p.name)
            b = anns.get(im["id"], [])
            recs.append(Record(name, str(p), b, "pos" if b else "neg", _group(name, p.stem, gs, scfg.get("group_regex"))))
    return recs


ADAPTERS = {"nienaber": adapt_nienaber, "yolo_dirs": adapt_yolo_dirs, "coco": adapt_coco}


# ============================================================================ per-image verification
HASH = 16  # 16x16 dHash = 256 bits (64-bit dHash is too coarse for similar-looking road scenes)


def dhash(img: Image.Image, size: int = HASH) -> str:
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def _to_xyxy(b: tuple, W: int, H: int) -> tuple[float, float, float, float]:
    fmt, a, c, w, h = b
    if fmt == "px_tl":
        return a, c, a + w, c + h
    return (a - w / 2) * W, (c - h / 2) * H, (a + w / 2) * W, (c + h / 2) * H


def verify_one(job: tuple) -> dict:
    """Open, check, resize and stage one image. Runs in a worker process."""
    rec, staging, ccfg = job
    out = {"rec": rec, "ok": False}
    src = Path(rec["src"])
    try:
        with Image.open(src) as im:
            im.verify()
        with Image.open(src) as im:
            fmt = im.format
            W, H = im.size
            exif_rot = 0
            try:
                exif_rot = int(im.getexif().get(0x0112, 1))
            except Exception:  # noqa: BLE001
                pass
            max_side = int(ccfg["max_side"])
            scale = min(1.0, max_side / max(W, H))
            if scale < 1 and fmt == "JPEG":
                im.draft("RGB", (int(W * scale) + 1, int(H * scale) + 1))
            im = im.convert("RGB")
            im.load()
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"corrupt/unreadable image: {type(e).__name__}: {str(e)[:120]}"
        return out
    if min(W, H) < int(ccfg["min_image_side"]):
        out["reason"] = f"image too small {W}x{H}"
        return out
    # --- boxes
    tol = float(ccfg["box_tolerance"])
    nw, nh = (round(W * scale), round(H * scale)) if scale < 1 else (W, H)
    labels, box_rej = [], Counter()
    for b in rec["boxes"]:
        x0, y0, x1, y1 = _to_xyxy(tuple(b), W, H)
        if not all(np.isfinite([x0, y0, x1, y1])):
            box_rej["non-finite"] += 1
            continue
        if x1 <= x0 or y1 <= y0:
            box_rej["empty/negative size"] += 1
            continue
        if x0 < -tol * W or y0 < -tol * H or x1 > W * (1 + tol) or y1 > H * (1 + tol):
            box_rej["outside image"] += 1
            continue
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        bw, bh = (x1 - x0) / W, (y1 - y0) / H
        if bw * nw < float(ccfg["min_box_px"]) or bh * nh < float(ccfg["min_box_px"]):
            box_rej["too small"] += 1
            continue
        if bw * bh > 0.9:
            box_rej["covers whole image"] += 1
            continue
        labels.append((0, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, bw, bh))
    out["box_rejects"] = dict(box_rej)
    if rec["role"] == "pos" and not labels:
        out["reason"] = "all boxes invalid: " + ", ".join(f"{k}={v}" for k, v in box_rej.items())
        return out
    # --- stage resized image
    if scale < 1:
        im = im.resize((nw, nh), Image.LANCZOS)
    uid_hash = hashlib.sha1(rec["src"].encode()).hexdigest()[:10]
    staged = Path(staging) / f"{uid_hash}.jpg"
    tmp = staged.with_suffix(".tmp.jpg")
    im.save(tmp, "JPEG", quality=int(ccfg["jpeg_quality"]))
    os.replace(tmp, staged)
    out.update(ok=True, staged=str(staged), w=W, h=H, nw=nw, nh=nh, labels=labels, dhash=dhash(im),
               exif_rot=exif_rot)
    return out


# ============================================================================ dedup + split
def _hash_words(h: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(h), dtype=">u8").astype(np.uint64)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(b, axis=-1).sum(-1)


def dedup(items: list[dict], max_dist: int) -> tuple[list[dict], list[dict]]:
    """Keep the first of each near-duplicate group (order = input order). Returns (kept, dropped)."""
    kept, dropped = [], []
    if not items:
        return kept, dropped
    words = len(_hash_words(items[0]["dhash"]))
    hashes = np.zeros((len(items), words), dtype=np.uint64)
    n = 0
    for it in items:
        h = _hash_words(it["dhash"])
        if n:
            d = _popcount(np.bitwise_xor(hashes[:n], h)).sum(1)
            j = int(np.argmin(d))
            if int(d[j]) <= max_dist:
                it["dup_of"] = kept[j]["rec"]["src"]
                dropped.append(it)
                continue
        hashes[n] = h
        n += 1
        kept.append(it)
    return kept, dropped


def assign_splits(items: list[dict], ratios: dict, seed: int) -> None:
    """Group-aware split, stratified by source and by (group has positives)."""
    rng = random.Random(seed)
    strata: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        rec = it["rec"]
        strata[rec["source"]][rec["group"]].append(it)
    for source in sorted(strata):
        groups = strata[source]
        pos_g = sorted(g for g, v in groups.items() if any(x["labels"] for x in v))
        neg_g = sorted(g for g, v in groups.items() if not any(x["labels"] for x in v))
        for glist in (pos_g, neg_g):
            rng.shuffle(glist)
            total = sum(len(groups[g]) for g in glist) or 1
            fill = dict.fromkeys(SPLITS, 0)
            for g in glist:
                # split whose fill is furthest below its target
                s = min(SPLITS, key=lambda k: (fill[k] / total - ratios[k], SPLITS.index(k)))
                for x in groups[g]:
                    x["split"] = s
                fill[s] += len(groups[g])


def select_negatives(items: list[dict], frac: float, seed: int) -> None:
    """Mark background images beyond `frac` of each split as spare (kept for classifier crops)."""
    rng = random.Random(seed + 1)
    for s in SPLITS:
        pos = [x for x in items if x["split"] == s and x["labels"]]
        neg = sorted((x for x in items if x["split"] == s and not x["labels"]), key=lambda x: x["rec"]["src"])
        want = int(round(len(pos) * frac / max(1e-9, 1 - frac))) if pos else len(neg)
        rng.shuffle(neg)
        for i, x in enumerate(neg):
            x["use"] = "background" if i < want else "spare"
        for x in pos:
            x["use"] = "positive"


def _uid(rec: dict) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(rec["src"]).stem)[:60]
    return f"{rec['source']}__{stem}__{hashlib.sha1(rec['src'].encode()).hexdigest()[:6]}"


def box_bucket(side_px: float) -> str:
    for lo, hi in zip(BOX_BUCKETS, BOX_BUCKETS[1:]):
        if side_px < hi:
            return f"{lo}-{hi}" if hi < 10_000 else f">={lo}"
    return f">={BOX_BUCKETS[-2]}"


# ============================================================================ stage
def run(cfg: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    ccfg = cfg["convert"]
    raw = path(cfg, "raw_dir")
    out = path(cfg, "dataset_dir")
    staging = out.parent / (out.name + "_staging")
    staging.mkdir(parents=True, exist_ok=True)
    rejects: list[dict] = []
    records: list[Record] = []
    for name, scfg in cfg.get("sources", {}).items():
        if not scfg.get("enabled", True):
            continue
        root = raw / name / "extracted"
        if not root.exists():
            raise FileNotFoundError(f"{root} missing - run the download stage first")
        fmt = scfg.get("format", "yolo_dirs")
        recs = ADAPTERS[fmt](name, root, scfg, rejects)
        LOG.info("%s: %d candidate images (%d positive)", name, len(recs), sum(r.role == "pos" for r in recs))
        records.extend(recs)
    if not records:
        raise RuntimeError("no images found in any source")

    # ---- verification (cached per image so a crash does not redo everything)
    cache_path = staging / "verify_cache.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for ln in cache_path.read_text().splitlines():
            try:
                d = json.loads(ln)
                if not d.get("ok") or Path(d["staged"]).exists():
                    cache[d["rec"]["src"] + "|" + json.dumps(d["rec"]["boxes"])] = d
            except (ValueError, KeyError):
                continue
    jobs, results = [], []
    for r in records:
        rd = asdict(r)
        k = rd["src"] + "|" + json.dumps(rd["boxes"])
        if k in cache:
            c = cache[k]
            c["rec"] = rd
            results.append(c)
        else:
            jobs.append((rd, str(staging), ccfg))
    LOG.info("verifying %d images (%d cached) with %d processes", len(jobs), len(results),
             cfg["resources"].get("io_workers", 4))
    nproc = max(1, int(cfg["resources"].get("io_workers", 4)))
    with open(cache_path, "a", encoding="utf-8") as cf:
        if nproc == 1:
            it = map(verify_one, jobs)
            ex = None
        else:
            ex = ProcessPoolExecutor(nproc)
            it = ex.map(verify_one, jobs, chunksize=8)
        try:
            for i, res in enumerate(it, 1):
                results.append(res)
                cf.write(json.dumps(res, default=str) + "\n")
                if i % 500 == 0:
                    cf.flush()
                    LOG.info("verified %d/%d", i, len(jobs))
        finally:
            if ex:
                ex.shutdown()

    ok = [r for r in results if r.get("ok")]
    for r in results:
        if not r.get("ok"):
            rejects.append({"source": r["rec"]["source"], "file": r["rec"]["src"], "reason": r.get("reason", "?")})
    box_rejects = Counter()
    for r in results:
        box_rejects.update(r.get("box_rejects", {}))

    # ---- de-duplication across sources (deterministic order: source order in config, then path)
    order = {n: i for i, n in enumerate(cfg.get("sources", {}))}
    ok.sort(key=lambda r: (order.get(r["rec"]["source"], 99), r["rec"]["src"]))
    kept, dups = dedup(ok, int(ccfg.get("dedup_hamming", 10)))
    for d in dups:
        rejects.append({"source": d["rec"]["source"], "file": d["rec"]["src"],
                        "reason": f"duplicate of {d['dup_of']}"})

    # ---- split + negative selection
    assign_splits(kept, ccfg["split"], int(ccfg.get("seed", 42)))
    select_negatives(kept, float(ccfg.get("negative_fraction", 0.15)), int(ccfg.get("seed", 42)))

    # ---- write dataset (fresh)
    for sub in ("images", "labels", "spare_negatives"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for s in SPLITS:
        for sub in ("images", "labels", "spare_negatives"):
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    manifest = []
    oversample = {n: max(1, int(s.get("oversample", 1) or 1)) for n, s in cfg.get("sources", {}).items()}
    n_copies: Counter = Counter()
    imgsz = int(cfg.get("detector", {}).get("imgsz", 640))
    hist: Counter = Counter()
    per_img_boxes: Counter = Counter()
    for it in kept:
        rec, s = it["rec"], it["split"]
        uid = _uid(rec)
        if it["use"] == "spare":
            dst = out / "spare_negatives" / s / f"{uid}.jpg"
        else:
            dst = out / "images" / s / f"{uid}.jpg"
            with open(out / "labels" / s / f"{uid}.txt", "w") as f:
                for c, cx, cy, w, h in it["labels"]:
                    f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        shutil.copyfile(it["staged"], dst)
        # `oversample: N` (source config): N-1 extra copies of its TRAIN images (labels too), written after
        # de-duplication and splitting so they never leak into val/test; not listed in manifest.csv
        if s == "train" and it["use"] != "spare" and oversample.get(rec["source"], 1) > 1:
            for k in range(1, oversample[rec["source"]]):
                shutil.copyfile(it["staged"], out / "images" / s / f"{uid}__os{k}.jpg")
                shutil.copyfile(out / "labels" / s / f"{uid}.txt", out / "labels" / s / f"{uid}__os{k}.txt")
                n_copies[rec["source"]] += 1
        k = imgsz / max(it["nw"], it["nh"])
        for _, _, _, w, h in it["labels"]:
            hist[box_bucket(((w * it["nw"] * k) * (h * it["nh"] * k)) ** 0.5)] += 1
        if it["use"] != "spare":
            per_img_boxes[min(len(it["labels"]), 10)] += 1
        manifest.append({"uid": uid, "source": rec["source"], "split": s, "use": it["use"],
                         "n_boxes": len(it["labels"]), "orig_w": it["w"], "orig_h": it["h"],
                         "w": it["nw"], "h": it["nh"], "group": rec["group"], "src": rec["src"],
                         "image": str(dst.relative_to(out))})
    with open(out / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest[0]))
        wr.writeheader()
        wr.writerows(manifest)
    data_yaml = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
                 "names": {0: "pothole"}, "nc": 1}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    # ---- report
    counts: dict = defaultdict(lambda: defaultdict(Counter))
    for m in manifest:
        counts[m["source"]][m["split"]][m["use"]] += 1
        counts[m["source"]][m["split"]]["boxes"] += m["n_boxes"]
    rej_reasons = Counter(re.sub(r"duplicate of .*", "duplicate", r["reason"]).split(":")[0] for r in rejects)
    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0),
        "counts": {s: {sp: dict(c) for sp, c in v.items()} for s, v in counts.items()},
        "totals": {sp: {"images": sum(1 for m in manifest if m["split"] == sp and m["use"] != "spare"),
                        "positive": sum(1 for m in manifest if m["split"] == sp and m["use"] == "positive"),
                        "background": sum(1 for m in manifest if m["split"] == sp and m["use"] == "background"),
                        "spare_negatives": sum(1 for m in manifest if m["split"] == sp and m["use"] == "spare"),
                        "boxes": sum(m["n_boxes"] for m in manifest if m["split"] == sp)} for sp in SPLITS},
        "boxes_per_image": {("10+" if k == 10 else str(k)): v for k, v in sorted(per_img_boxes.items())},
        "box_size_hist_px_at_imgsz": {k: hist[k] for k in sorted(hist, key=lambda x: int(re.findall(r"\d+", x)[0]))},
        "rejected_boxes": dict(box_rejects),
        "rejected_files": dict(rej_reasons),
        "exif_rotated_images": sum(1 for r in ok if r.get("exif_rot", 1) not in (0, 1)),
        "duplicates_removed": len(dups),
        "oversampled_train_copies": dict(n_copies),
    }
    write_json_atomic(out / "report.json", report)
    with open(out / "rejected.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["source", "file", "reason"])
        wr.writeheader()
        wr.writerows(rejects)
    md = _report_md(report)
    (out / "report.md").write_text(md)
    LOG.info("dataset written to %s\n%s", out, md)
    if notifier:
        notifier.send("dataset verified + converted", md + f"\nRejected file list: {out / 'rejected.csv'}")
    return {"dataset": str(out), "totals": report["totals"], "rejected": len(rejects), "seconds": report["seconds"]}


def _report_md(r: dict) -> str:
    lines = ["# Verification report", "", f"time: {fmt_dur(r['seconds'])}", "", "## Split totals (detector)"]
    lines.append("split   images  positive  background  boxes  spare_neg")
    for sp, t in r["totals"].items():
        lines.append(f"{sp:6s} {t['images']:7d} {t['positive']:9d} {t['background']:11d} {t['boxes']:6d} "
                     f"{t['spare_negatives']:10d}")
    lines += ["", "## Per source / split"]
    for src, v in r["counts"].items():
        for sp, c in v.items():
            lines.append(f"{src:12s} {sp:6s} " + ", ".join(f"{k}={n}" for k, n in sorted(c.items())))
    lines += ["", "## Boxes per image", ", ".join(f"{k}: {v}" for k, v in r["boxes_per_image"].items()),
              "", "## Box size (sqrt(area) px at detector imgsz)",
              ", ".join(f"{k}: {v}" for k, v in r["box_size_hist_px_at_imgsz"].items()),
              "", "## Rejected files", ", ".join(f"{k}: {v}" for k, v in r["rejected_files"].items()) or "none",
              "", "## Rejected boxes", ", ".join(f"{k}: {v}" for k, v in r["rejected_boxes"].items()) or "none",
              "", f"duplicates removed: {r['duplicates_removed']}, EXIF-rotated images: {r['exif_rotated_images']}"]
    if r.get("oversampled_train_copies"):
        lines += ["", "oversampled train copies: " + ", ".join(f"{k}: {v}" for k, v in r["oversampled_train_copies"].items())]
    return "\n".join(lines)
