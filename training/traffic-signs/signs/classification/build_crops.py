"""Stage 4 - classifier dataset  <crops_dir>/{train,val,test}/<code>/*.jpg  (ultralytics classify layout).

Sources (each toggled in config.yaml):
  GTSRB (43 codes)  DFG (mapped codes)  local crops (folders -> codes)
  Open Images GT boxes of the detector dataset: Traffic light -> traffic_light, Stop sign -> stop,
      generic Traffic sign -> unknown_sign (capped; their exact type is unknown)
  not_a_sign = (a) Open Images negative objects (person, motorcycle, plate, billboard, tree, street light, ...)
               (b) detector false positives on train/val (needs the trained detector)
               (c) random sign-sized street patches away from every sign/light box
Every crop is cut with the API rule (classification/cropping.py, pad_ratio -> card crop_pad_ratio).
Balance: cap per class (train / eval), train oversampled (file copies) up to min_per_class_train.
Open Images crops keep the split of their image (no leakage); GTSRB train/val split by track.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ..common import PROJECT_DIR, SPLITS, cap_threads, fmt_dur, path, write_json_atomic
from ..common.notify import Notifier, kv_table
from ..data.taxonomy import Taxonomy, load_taxonomy
from .cropping import iou_matrix, padded_crop
from ..data import own
from ..data.synth_signs import degrade, generate, templates_by_code
from .sources import dfg_records, gtsrb_records, local_records

LOG = logging.getLogger("signs.crops")


# ============================================================================ helpers (pure, tested)
def balanced_take(recs: list[dict], n: int, key: str, rng: random.Random) -> list[dict]:
    """Take up to n records, round robin over the values of `key` (keeps source / category diversity)."""
    groups: dict[str, list] = defaultdict(list)
    for r in recs:
        groups[r.get(key) or ""].append(r)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    out: list[dict] = []
    while len(out) < n and any(groups[k] for k in order):
        for k in order:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def class_cap(c: dict, split: str, code: str, tax: Taxonomy) -> int:
    if split != "train":
        return int(c["max_per_class_eval"])
    if code == tax.reject:
        return int(c["not_a_sign"]["max_train"])
    if code == tax.unknown:
        return int(c.get("openimages_unknown_max", c["max_per_class_train"]))
    if code == tax.light:
        return int(c.get("openimages_light_max", c["max_per_class_train"]))
    return int(c["max_per_class_train"])


def take_not_a_sign(recs: list[dict], n: int, shares: dict, rng: random.Random) -> list[dict]:
    """Mix objects / hard / random by share; a short kind is filled from the others; objects balanced per category."""
    by_kind: dict[str, list] = defaultdict(list)
    for r in recs:
        by_kind[r["kind"]].append(r)
    # "own" = what our validators rejected (billboards, motorbikes, trees ... on our cameras): taken first
    want = {k: int(round(n * float(shares.get(f"share_{k}", 0)))) for k in ("own", "objects", "hard", "random")}
    out, rest = [], []
    for k, w in want.items():
        got = balanced_take(by_kind.get(k, []), w, "category", rng)
        out += got
        used = {id(r) for r in got}
        rest += [r for r in by_kind.get(k, []) if id(r) not in used]
    if len(out) < n:
        out += balanced_take(rest, n - len(out), "category", rng)
    return out[:n]


def random_patches(W: int, H: int, dims: list[tuple[float, float]], n: int, avoid: np.ndarray,
                   rng: random.Random, max_iou: float = 0.05, tries: int = 50) -> list[tuple]:
    """Sign-sized boxes (w, h sampled from real sign boxes) anywhere in the image, away from `avoid`."""
    out = []
    for _ in range(n):
        for _ in range(tries):
            if dims:
                bw, bh = rng.choice(dims)
            else:
                bw = rng.uniform(0.02, 0.1) * W
                bh = bw * rng.uniform(0.7, 1.4)
            bw, bh = float(min(max(bw, 12), 0.5 * W)), float(min(max(bh, 12), 0.5 * H))
            cx, cy = rng.uniform(bw / 2, W - bw / 2), rng.uniform(bh / 2, H - bh / 2)
            box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            if len(avoid) and iou_matrix(np.array([box]), avoid).max() >= max_iou:
                continue
            out.append(box)
            break
    return out


# ============================================================================ Open Images records
def _load_detector_dataset(ds: Path) -> tuple[list[dict], dict]:
    man_p = ds / "manifest.csv"
    if not man_p.exists():
        return [], {}
    with open(man_p, newline="") as f:
        man = list(csv.DictReader(f))
    objs = {}
    op = ds / "objects.jsonl"
    if op.exists():
        for ln in op.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                objs[d["uid"]] = d
    return man, objs


def openimages_records(man: list[dict], objs: dict, ds: Path, tax: Taxonomy, c: dict, rng: random.Random,
                       hard: dict) -> list[dict]:
    recs = []
    nas = c["not_a_sign"]
    obj_classes = set(nas.get("object_classes", []))
    min_px = float(c["min_crop_px"])
    dims = []
    for m in man:
        W, H = int(m["w"]), int(m["h"])
        d = objs.get(m["uid"], {})
        signs = [(s["label"], (s["xyxy"][0] * W, s["xyxy"][1] * H, s["xyxy"][2] * W, s["xyxy"][3] * H))
                 for s in d.get("signs", [])]
        for k, (lab, b) in enumerate(signs):
            code = tax.oi_classifier.get(lab)
            if not code or min(b[2] - b[0], b[3] - b[1]) < min_px:
                continue
            dims.append((b[2] - b[0], b[3] - b[1]))
            recs.append({"split": m["split"], "code": code, "kind": "openimages", "category": lab,
                         "src": str(ds / m["image"]), "box": b, "uid": f"{m['uid']}_s{k}", "source": "openimages"})
        sign_arr = np.array([b for _, b in signs]).reshape(-1, 4)
        # (a) negative objects
        for k, o in enumerate(d.get("objects", [])):
            if o["label"] not in obj_classes:
                continue
            x0, y0, x1, y1 = o["xyxy"]
            if (x1 - x0) * (y1 - y0) > float(nas.get("object_max_area", 0.35)):
                continue
            b = (x0 * W, y0 * H, x1 * W, y1 * H)
            if min(b[2] - b[0], b[3] - b[1]) < min_px:
                continue
            if len(sign_arr) and iou_matrix(np.array([b]), sign_arr).max() >= float(nas.get("object_overlap_max", 0.05)):
                continue
            recs.append({"split": m["split"], "code": tax.reject, "kind": "objects", "category": o["label"],
                         "src": str(ds / m["image"]), "box": b, "uid": f"{m['uid']}_o{k}", "source": "openimages"})
        # (b) detector false positives
        for k, h in enumerate(hard.get(m["uid"], [])):
            recs.append({"split": m["split"], "code": tax.reject, "kind": "hard", "category": h[5],
                         "src": str(ds / m["image"]), "box": tuple(h[:4]), "uid": f"{m['uid']}_h{k}",
                         "source": "openimages", "conf": round(h[4], 4)})
    # (c) random patches (after all sign dims are known)
    per = int(c.get("random_patches_per_image", 2))
    for m in man:
        W, H = int(m["w"]), int(m["h"])
        d = objs.get(m["uid"], {})
        avoid = np.array([(s["xyxy"][0] * W, s["xyxy"][1] * H, s["xyxy"][2] * W, s["xyxy"][3] * H)
                          for s in d.get("signs", [])]).reshape(-1, 4)
        for k, b in enumerate(random_patches(W, H, dims, per, avoid, rng)):
            recs.append({"split": m["split"], "code": tax.reject, "kind": "random", "category": "random_patch",
                         "src": str(ds / m["image"]), "box": b, "uid": f"{m['uid']}_r{k}", "source": "openimages"})
    return recs


# ============================================================================ writing
def write_crops(selected: list[dict], out: Path, pad: float, max_side: int) -> list[dict]:
    rows = []
    cur_src, cur_img = None, None
    for i, r in enumerate(sorted(selected, key=lambda r: r["src"]), 1):
        if r["src"] != cur_src:
            try:
                with Image.open(r["src"]) as im:
                    cur_img = im.convert("RGB")
            except Exception as e:  # noqa: BLE001
                LOG.warning("cannot open %s (%s)", r["src"], e)
                cur_img = None
            cur_src = r["src"]
        if cur_img is None:
            continue
        if r["box"] is None:
            crop = cur_img
            if max(crop.size) > max_side:
                s = max_side / max(crop.size)
                crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.BILINEAR)
        else:
            crop = padded_crop(cur_img, r["box"], pad, max_side)
        if r.get("degrade"):                      # a sharp public crop, seen as our cameras see signs
            crop = degrade(crop, random.Random(r["uid"]))
        name = f"{r['uid']}.jpg"
        d = out / r["split"] / r["code"]
        d.mkdir(parents=True, exist_ok=True)
        crop.save(d / name, quality=95)
        rows.append({"split": r["split"], "cls": r["code"], "kind": r["kind"], "category": r.get("category", ""),
                     "file": name, "source": r.get("source", "")})
        if i % 5000 == 0:
            LOG.info("crops written %d/%d", i, len(selected))
    return rows


def oversample(out: Path, code: str, target: int, rng: random.Random) -> int:
    d = out / "train" / code
    files = sorted(d.glob("*.jpg"))
    if not files or len(files) >= target:
        return 0
    n = 0
    while len(files) + n < target:
        src = files[n % len(files)]
        dst = d / f"dup{n // len(files) + 1}_{src.name}"
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copyfile(src, dst)
        n += 1
    return n


def repeat_own(out: Path, rows: list[dict], times: int, reject: str) -> int:
    """Extra copies of OUR validated sign crops in train (not the rejected ones: there are plenty): a few real
    crops per class must not drown among hundreds of drawn ones."""
    n = 0
    for r in rows:
        if r["split"] != "train" or r["kind"] != "own" or r["cls"] == reject:
            continue
        src = out / "train" / r["cls"] / r["file"]
        for k in range(1, max(1, times)):
            dst = src.with_name(f"rep{k}_{src.name}")
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copyfile(src, dst)
            n += 1
    return n


def ensure_eval_folders(out: Path, codes: list[str]) -> dict:
    """Ultralytics/torchvision need every class folder non-empty in each split. A class without val/test crops
    gets ONE placeholder copied from train (excluded from the test metrics, reported)."""
    placeholders = {}
    for s in ("val", "test"):
        for code in codes:
            d = out / s / code
            d.mkdir(parents=True, exist_ok=True)
            if not any(d.glob("*.jpg")):
                src = next(iter(sorted((out / "train" / code).glob("*.jpg"))))
                shutil.copyfile(src, d / f"placeholder_{src.name}")
                placeholders.setdefault(s, []).append(code)
    return placeholders


# ============================================================================ stage
def run(cfg: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    c = cfg["crops"]
    tax = load_taxonomy(cfg)
    out = path(cfg, "crops_dir")
    if (out / ".done").exists():
        LOG.info("crops already built: %s", out)
        return {"status": "cached", "crops": str(out)}
    shutil.rmtree(out, ignore_errors=True)
    seed = 42
    rng = random.Random(seed)
    srcs = cfg.get("sources", {})
    raw = path(cfg, "raw_dir")
    recs: list[dict] = []
    report: dict = {"sources": {}}
    backgrounds: dict[str, list[str]] = {}

    for name, s in srcs.items():
        if not s.get("enabled", True):
            continue
        t = s.get("type")
        if t == "gtsrb":
            r = gtsrb_records(raw / name / "extracted", tax, float(s.get("val_fraction", 0.15)), seed, name)
            report["sources"][name] = {"crops": len(r)}
        elif t == "dfg":
            r, skipped = dfg_records(raw / name / "extracted", tax, float(s.get("val_fraction", 0.15)), seed,
                                     s.get("unmapped", "exclude"), float(c["min_crop_px"]), name)
            report["sources"][name] = {"crops": len(r), "skipped": dict(skipped.most_common(20))}
        elif t == "local_crops":
            d = Path(s.get("local_crops_dir", ""))
            d = d if d.is_absolute() else Path(cfg["paths"]["work_dir"]) / d
            r, rep = local_records(d, tax, s, seed, name)
            report["sources"][name] = {"crops": len(r), **rep}
            if rep.get("skipped_full_frames"):
                LOG.warning("local crops: skipped full frames (not crops): %s", rep["skipped_full_frames"])
        elif t == "own_crops":
            d = Path(s.get("own_dir", "data/own"))
            own_data = own.load(d if d.is_absolute() else Path(cfg["paths"]["work_dir"]) / d)
            split_of = own.splits(own_data, s.get("split"))
            r, rep = own.crop_records(own_data, split_of, set(tax.signs), tax.unknown, tax.reject, name)
            backgrounds = own.background_frames(own_data, split_of)
            report["sources"][name] = {"crops": len(r), **rep}
            if rep.get("unknown_codes"):
                LOG.warning("own crops with a code missing from the taxonomy (not used): %s", rep["unknown_codes"])
        elif t == "synthetic":
            continue                               # after the loop: needs the own frames as backgrounds
        else:
            continue
        recs += r

    for name, s in srcs.items():
        if s.get("enabled", True) and s.get("type") == "synthetic":
            d = Path(s.get("templates_dir", "templates"))
            tpl = templates_by_code(d if d.is_absolute() else PROJECT_DIR / d)
            per = {"train": int(s.get("per_class_train", 600)), "val": int(s.get("per_class_val", 60))}
            r = generate(tpl, sorted(c_ for c_ in tpl if c_ in tax.signs), path(cfg, "raw_dir") / name, per,
                         backgrounds, seed)
            report["sources"][name] = {"crops": len(r), "classes_drawn": len({x["code"] for x in r}),
                                       "templates_without_a_code": sorted(c_ for c_ in tpl if c_ not in tax.signs),
                                       "backgrounds": {k: len(v) for k, v in backgrounds.items()}}
            LOG.info("synthetic crops: %d of %d classes", len(r), len({x["code"] for x in r}))
            recs += r

    # Open Images: GT sign/light crops + not_a_sign (objects, detector false positives, random patches)
    ds = path(cfg, "dataset_dir")
    man, objs = _load_detector_dataset(ds)
    hard: dict = {}
    det_w = path(cfg, "runs_dir") / "detector" / "train" / "weights" / "best.pt"
    if man and c.get("hard_negative_splits") and det_w.exists():
        from ultralytics import YOLO

        from ..detection.hard_negatives import mine

        cap_threads(cfg)
        items = [m for m in man if m["split"] in c["hard_negative_splits"]]
        rng_h = random.Random(seed + 3)
        rng_h.shuffle(items)
        items = items[:int(c.get("hard_negative_max_images", 4000))]
        LOG.info("mining detector false positives on %d images", len(items))
        hard = mine(YOLO(str(det_w)), items, ds, objs, c, int(cfg["detector"]["imgsz"]),
                    float(cfg["calibrate"].get("fp_ioa_min", 0.5)))
    elif man and c.get("hard_negative_splits"):
        LOG.warning("detector weights %s not found - not_a_sign without detector false positives", det_w)
    if man:
        r = openimages_records(man, objs, ds, tax, c, rng, hard)
        report["sources"]["openimages"] = {"crops_candidates": len(r), "hard_negative_images": len(hard)}
        recs += r
    if not recs:
        raise RuntimeError("no classifier crops: enable at least one classifier source")

    # ---- caps / balance per (split, class)
    by: dict[tuple, list] = defaultdict(list)
    for r in recs:
        by[(r["split"], r["code"])].append(r)
    selected = []
    for (split, code), lst in sorted(by.items()):
        n = class_cap(c, split, code, tax)
        if code == tax.reject:
            selected += take_not_a_sign(lst, n, c["not_a_sign"], rng)
        else:
            selected += balanced_take(lst, n, "kind", rng)
    share = float(c.get("degrade_share", 0.0))    # sharp public crops shown as our cameras would show them
    for r in selected:
        if share > 0 and r["split"] == "train" and r["kind"] in ("gtsrb", "dfg") \
                and random.Random(r["uid"]).random() < share:
            r["degrade"] = True
    codes = sorted({r["code"] for r in selected if r["split"] == "train"})
    dropped = sorted({r["code"] for r in selected} - set(codes))
    if dropped:
        LOG.warning("classes without train crops are dropped: %s", dropped)
        selected = [r for r in selected if r["code"] in codes]
    if len(codes) < 2:
        raise RuntimeError(f"the classifier needs >= 2 classes with train crops, got {codes}")

    rows = write_crops(selected, out, float(c["pad_ratio"]), int(c.get("max_side", 256)))
    own_copies = repeat_own(out, rows, int(c.get("own_repeat_train", 1)), tax.reject)
    dups = {code: oversample(out, code, int(c["min_per_class_train"]), rng) for code in codes}
    placeholders = ensure_eval_folders(out, codes)
    with open(out / "crops.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "cls", "kind", "category", "file", "source"])
        wr.writeheader()
        wr.writerows(rows)
    counts = {s: dict(sorted(Counter(r["cls"] for r in rows if r["split"] == s).items())) for s in SPLITS}
    nas = {s: dict(Counter(f"{r['kind']}:{r['category']}" for r in rows
                           if r["split"] == s and r["cls"] == tax.reject).most_common()) for s in SPLITS}
    report.update({"classes": codes, "n_classes": len(codes), "counts": counts, "not_a_sign": nas,
                   "oversampled_train": {k: v for k, v in dups.items() if v}, "placeholders": placeholders,
                   "own_sign_copies_train": own_copies,
                   "kinds": {sp: dict(Counter(r["kind"] for r in rows if r["split"] == sp)) for sp in SPLITS},
                   "dropped_classes": dropped, "pad_ratio": float(c["pad_ratio"]),
                   "seconds": round(time.time() - t0)})
    write_json_atomic(out / "crops_report.json", report)
    (out / ".done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    LOG.info("crops: %d classes, train %d / val %d / test %d", len(codes), *(sum(counts[s].values()) for s in SPLITS))
    if notifier:
        rows_t = {"classes": len(codes),
                  **{f"{s} crops": sum(counts[s].values()) for s in SPLITS},
                  "smallest train classes": ", ".join(f"{k}={v}" for k, v in sorted(counts["train"].items(),
                                                                                       key=lambda kv: kv[1])[:5]),
                  "not_a_sign (train)": ", ".join(f"{k}={v}" for k, v in list(nas["train"].items())[:12]),
                  "oversampled": ", ".join(f"{k}+{v}" for k, v in dups.items() if v) or "-",
                  "where the train crops come from": ", ".join(f"{k}={v}" for k, v in report["kinds"]["train"].items()),
                  "own test crops (our videos, kept aside)": report["kinds"]["test"].get("own", 0),
                  "placeholders (no val/test data)": json.dumps(placeholders) if placeholders else "-",
                  "time": fmt_dur(time.time() - t0)}
        t, h = kv_table(rows_t, "Classifier crops built")
        notifier.send("classifier crops built", t, h)
    return {"crops": str(out), "classes": codes, "counts": {s: sum(v.values()) for s, v in counts.items()},
            "seconds": round(time.time() - t0)}
