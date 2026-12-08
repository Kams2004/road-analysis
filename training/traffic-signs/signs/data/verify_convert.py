"""Stage 2 - verify the Open Images subset and convert it to a YOLO detector dataset.

Output (<dataset_dir>, detector only):
  images/{train,val,test}/<uid>.jpg   labels/{train,val,test}/<uid>.txt  (0 traffic_sign, 1 traffic_light,
                                                                          empty = hard-negative street image)
  data.yaml  manifest.csv  objects.jsonl (negative-object boxes per image: person, plate, tree, ...)
  report.json  report.md  rejected.csv
Official Open Images splits are kept (train -> train, validation -> val, test -> test).
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from PIL import Image, ImageFile

from ..common import SPLITS, fmt_dur, path, write_json_atomic
from ..common.notify import Notifier
from .taxonomy import load_taxonomy

LOG = logging.getLogger("signs.convert")
ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 200_000_000
BOX_BUCKETS = [0, 8, 16, 32, 64, 128, 256, 10_000]


def box_bucket(side_px: float) -> str:
    for lo, hi in zip(BOX_BUCKETS, BOX_BUCKETS[1:]):
        if side_px < hi:
            return f"{lo}-{hi}" if hi < 10_000 else f">={lo}"
    return f">={BOX_BUCKETS[-2]}"


def yolo_labels(boxes: list[dict], cls_map: dict[str, str], class_ids: dict[str, int], nw: int, nh: int,
                imgsz: int, min_box_px: float) -> tuple[list[tuple], Counter, list[float]]:
    """Open Images boxes (normalized xyxy) -> YOLO rows. Drops boxes whose short side < min_box_px at imgsz."""
    k = imgsz / max(nw, nh)
    rows, rej, sides = [], Counter(), []
    for b in boxes:
        det_cls = cls_map.get(b["label"])
        if det_cls is None:
            rej["unmapped class"] += 1
            continue
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b["xyxy"])
        if x1 <= x0 or y1 <= y0:
            rej["empty/negative size"] += 1
            continue
        bw, bh = x1 - x0, y1 - y0
        if min(bw * nw * k, bh * nh * k) < min_box_px:
            rej["too small at imgsz"] += 1
            continue
        if bw * bh > 0.9:
            rej["covers whole image"] += 1
            continue
        rows.append((class_ids[det_cls], (x0 + x1) / 2, (y0 + y1) / 2, bw, bh))
        sides.append(((bw * nw * k) * (bh * nh * k)) ** 0.5)
    return rows, rej, sides


def convert_one(job: tuple) -> dict:
    """Verify + resize one image and write image/label. Runs in a worker process."""
    it, src_img, dst_img, dst_lab, ccfg, cls_map, class_ids, imgsz = job
    out = {"id": it["id"], "ok": False}
    try:
        with Image.open(src_img) as im:
            im.verify()
        with Image.open(src_img) as im:
            W, H = im.size
            scale = min(1.0, int(ccfg["max_side"]) / max(W, H))
            if scale < 1 and im.format == "JPEG":
                im.draft("RGB", (int(W * scale) + 1, int(H * scale) + 1))
            im = im.convert("RGB")
            im.load()
    except FileNotFoundError:
        out["reason"] = "image not downloaded"
        return out
    except Exception as e:  # noqa: BLE001
        out["reason"] = f"corrupt/unreadable image: {type(e).__name__}"
        return out
    if min(W, H) < int(ccfg["min_image_side"]):
        out["reason"] = f"image too small {W}x{H}"
        return out
    nw, nh = (round(W * scale), round(H * scale)) if scale < 1 else (W, H)
    rows, rej, sides = yolo_labels(it["boxes"], cls_map, class_ids, nw, nh, imgsz, float(ccfg["min_box_px"]))
    if it["role"] == "pos" and not rows and ccfg.get("drop_image_if_all_boxes_tiny", True):
        out["reason"] = "all boxes invalid/too small: " + ", ".join(f"{k}={v}" for k, v in rej.items())
        out["box_rejects"] = dict(rej)
        return out
    if im.size != (nw, nh):
        im = im.resize((nw, nh), Image.LANCZOS)
    tmp = Path(dst_img).with_suffix(".tmp.jpg")
    im.save(tmp, "JPEG", quality=int(ccfg["jpeg_quality"]))  # no EXIF written: pixels exactly as annotated
    os.replace(tmp, dst_img)
    with open(dst_lab, "w") as f:
        for c, cx, cy, w, h in rows:
            f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    out.update(ok=True, w=nw, h=nh, orig_w=W, orig_h=H, n_boxes=len(rows),
               n_sign=sum(1 for r in rows if r[0] == 0), n_light=sum(1 for r in rows if r[0] == 1),
               box_rejects=dict(rej), sides=sides)
    return out


def repeat_positives(out: Path, manifest: list[dict], repeat: dict[str, int]) -> int:
    """Extra copies (hard links) of the TRAIN images with a box of the sources that ask for it
    (`repeat_positive_train`): our own few signs weigh as much as the public set's thousands. The copies are
    training files only - not in the manifest, so never evaluated nor mined."""
    for old in list((out / "images" / "train").glob("rep*_*.jpg")) + list((out / "labels" / "train").glob("rep*_*.txt")):
        old.unlink()
    n = 0
    for m in manifest:
        if m["split"] != "train" or m["use"] != "positive":
            continue
        for k in range(1, max(1, repeat.get(m["source"], 1))):
            for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
                src = out / sub / "train" / f"{m['uid']}{ext}"
                dst = out / sub / "train" / f"rep{k}_{m['uid']}{ext}"
                try:
                    dst.hardlink_to(src)
                except OSError:
                    dst.write_bytes(src.read_bytes())
            n += 1
    return n


def run(cfg: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    tax = load_taxonomy(cfg)
    ccfg = cfg["convert"]
    out = path(cfg, "dataset_dir")
    imgsz = int(cfg["detector"]["imgsz"])
    class_ids = {c: i for i, c in enumerate(tax.detector_classes)}
    items: list[tuple[str, dict, dict]] = []
    for name, src in cfg.get("sources", {}).items():
        if src.get("enabled", True) and src.get("type") == "openimages":
            raw = path(cfg, "raw_dir") / name
            for f in sorted(raw.glob("selection_*.jsonl")):
                for ln in f.read_text().splitlines():
                    if ln.strip():
                        items.append((name, src, json.loads(ln)))
        elif src.get("enabled", True) and src.get("type") == "own_frames":
            from . import own

            d = Path(src.get("own_dir", "data/own"))
            data = own.load(d if d.is_absolute() else Path(cfg["paths"]["work_dir"]) / d)
            split_of = own.splits(data, src.get("split"))
            got = own.frame_items(data, split_of)
            LOG.info("own frames (%s): %d, with a sign %d", name, len(got), sum(1 for i in got if i["boxes"]))
            items += [(name, src, i) for i in got]
    if not items:
        raise RuntimeError("no detector images: enable sources.openimages and run the download stage")
    for sub in ("images", "labels"):
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    cache_path = out / "convert_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for ln in cache_path.read_text().splitlines():
            try:
                d = json.loads(ln)
                cache[d["uid"]] = d
            except (ValueError, KeyError):
                continue
    jobs, results, meta = [], [], {}
    for name, src, it in items:
        split = src.get("split_map", {}).get(it["subset"], it["subset"])
        uid = it.get("uid") or f"oi_{it['subset']}_{it['id']}"
        it["uid"] = uid
        dst_img = out / "images" / split / f"{uid}.jpg"
        dst_lab = out / "labels" / split / f"{uid}.txt"
        meta[uid] = (name, split, it)
        c = cache.get(uid)
        if c and (not c.get("ok") or (dst_img.exists() and dst_lab.exists())):
            results.append(c)
            continue
        src_img = it.get("src") or path(cfg, "raw_dir") / name / "images" / it["subset"] / f"{it['id']}.jpg"
        jobs.append((it, str(src_img), str(dst_img), str(dst_lab), ccfg, src["classes"], class_ids, imgsz))
    LOG.info("converting %d images (%d cached)", len(jobs), len(results))
    nproc = max(1, int(cfg["resources"].get("io_workers", 4)))
    with open(cache_path, "a", encoding="utf-8") as cf:
        ex = ProcessPoolExecutor(nproc) if nproc > 1 and len(jobs) > 1 else None
        it_res = ex.map(convert_one, jobs, chunksize=8) if ex else map(convert_one, jobs)
        try:
            for i, (job, res) in enumerate(zip(jobs, it_res), 1):
                res["uid"] = job[0]["uid"]
                results.append(res)
                cf.write(json.dumps(res) + "\n")
                if i % 1000 == 0:
                    cf.flush()
                    LOG.info("converted %d/%d", i, len(jobs))
        finally:
            if ex:
                ex.shutdown()

    manifest, rejects, hist = [], [], Counter()
    box_rej: Counter = Counter()
    with open(out / "objects.jsonl", "w", encoding="utf-8") as of:
        for r in results:
            name, split, it = meta[r["uid"]]
            box_rej.update(r.get("box_rejects", {}))
            if not r.get("ok"):
                rejects.append({"source": name, "file": f"{it['subset']}/{it['id']}", "reason": r.get("reason", "?")})
                continue
            for s in r.get("sides", []):
                hist[box_bucket(s)] += 1
            manifest.append({"uid": r["uid"], "source": name, "split": split,
                             "use": "positive" if r["n_boxes"] else "background", "role": it["role"],
                             "n_boxes": r["n_boxes"], "n_sign": r["n_sign"], "n_light": r["n_light"],
                             "w": r["w"], "h": r["h"], "orig_w": r["orig_w"], "orig_h": r["orig_h"],
                             "oi_id": it["id"], "image": f"images/{split}/{r['uid']}.jpg"})
            objs = [{"label": o["label"], "xyxy": o["xyxy"]} for o in it.get("objects", []) if not o.get("group")]
            sign_boxes = [{"label": b["label"], "xyxy": b["xyxy"]} for b in it["boxes"]]
            of.write(json.dumps({"uid": r["uid"], "split": split, "objects": objs, "signs": sign_boxes}) + "\n")
    if not manifest:
        raise RuntimeError("no valid detector images after verification")
    copies = repeat_positives(out, manifest, {n: int(s.get("repeat_positive_train", 1))
                                              for n, s in cfg.get("sources", {}).items()})
    with open(out / "manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest[0]))
        wr.writeheader()
        wr.writerows(manifest)
    data_yaml = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
                 "names": dict(enumerate(tax.detector_classes)), "nc": len(tax.detector_classes)}
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    totals = {}
    by_source = {f"{src} {sp}": f"{sum(1 for m in manifest if m['source'] == src and m['split'] == sp)} images, "
                                f"{sum(m['n_boxes'] for m in manifest if m['source'] == src and m['split'] == sp)} boxes"
                 for src in sorted({m["source"] for m in manifest}) for sp in SPLITS}
    for sp in SPLITS:
        ms = [m for m in manifest if m["split"] == sp]
        totals[sp] = {"images": len(ms), "positive": sum(m["use"] == "positive" for m in ms),
                      "background": sum(m["use"] == "background" for m in ms),
                      "traffic_sign_boxes": sum(m["n_sign"] for m in ms),
                      "traffic_light_boxes": sum(m["n_light"] for m in ms)}
    report = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0), "totals": totals,
              "box_size_hist_px_at_imgsz": {k: hist[k] for k in sorted(hist, key=lambda x: int(re.findall(r"\d+", x)[0]))},
              "rejected_boxes": dict(box_rej),
              "rejected_files": dict(Counter(r["reason"].split(":")[0] for r in rejects)), "imgsz": imgsz,
              "by_source": by_source, "repeated_train_positives": copies}
    write_json_atomic(out / "report.json", report)
    with open(out / "rejected.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["source", "file", "reason"])
        wr.writeheader()
        wr.writerows(rejects)
    md = _report_md(report)
    (out / "report.md").write_text(md)
    LOG.info("detector dataset written to %s\n%s", out, md)
    if notifier:
        notifier.send("detector dataset verified + converted", md + f"\nRejected file list: {out / 'rejected.csv'}")
    return {"dataset": str(out), "totals": totals, "rejected": len(rejects), "seconds": report["seconds"]}


def _report_md(r: dict) -> str:
    lines = ["# Detector dataset report", "", f"time: {fmt_dur(r['seconds'])}", "",
             "split   images  positive  background  sign_boxes  light_boxes"]
    for sp, t in r["totals"].items():
        lines.append(f"{sp:6s} {t['images']:7d} {t['positive']:9d} {t['background']:11d} "
                     f"{t['traffic_sign_boxes']:11d} {t['traffic_light_boxes']:12d}")
    lines += ["", f"## Box size (sqrt(area) px at imgsz {r['imgsz']})",
              ", ".join(f"{k}: {v}" for k, v in r["box_size_hist_px_at_imgsz"].items()),
              "", "## By source", *[f"{k}: {v}" for k, v in r.get("by_source", {}).items()],
              f"extra training copies of own positive images: {r.get('repeated_train_positives', 0)}",
              "", "## Rejected files", ", ".join(f"{k}: {v}" for k, v in r["rejected_files"].items()) or "none",
              "", "## Rejected boxes", ", ".join(f"{k}: {v}" for k, v in r["rejected_boxes"].items()) or "none"]
    return "\n".join(lines)

