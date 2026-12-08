"""Open Images V7 - download only what the sign detector needs.

1. class-descriptions-boxable.csv -> MIDs of the configured display names (logged; missing name = hard error).
2. Official bbox CSV of each subset (train 2.26 GB, resumable) streamed line by line:
     pass 1: sign/light/stop boxes of every image + which negative objects each image contains (bitmask);
     selection: capped positives (round robin stop / light / sign so rare classes are kept) and
                `negative_fraction` hard-negative images (round robin over the negative categories, rarest first)
                that contain people, motorcycles, plates, billboards, trees, street lights ... but NO sign box;
     pass 2: boxes of the negative objects inside the selected images (classifier not_a_sign crops + attributing
             detector false positives to people / plates / trees ... in the evaluation).
3. Images fetched from the public bucket (https://open-images-dataset.s3.amazonaws.com/<subset>/<id>.jpg) with a
   thread pool; each file is written atomically, so a restart only fetches what is missing.

Layout: <raw_dir>/openimages/{csv/, selection_<subset>.jsonl, images/<subset>/<id>.jpg, failed_<subset>.json}
"""
from __future__ import annotations

import csv
import json
import logging
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from ..common import fmt_dur, path, read_json, write_json_atomic
from .download import UA, ProgressMailer, http_download
from ..common.notify import Notifier, kv_table

LOG = logging.getLogger("signs.openimages")
SUBSETS = ("train", "validation", "test")


# ============================================================================ CSV helpers (pure, tested)
def resolve_mids(class_csv: Path, names: list[str]) -> dict[str, str]:
    """Display name -> MID. Raises if a configured name does not exist (catches renamed classes)."""
    found: dict[str, str] = {}
    with open(class_csv, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1] in names:
                found[row[1]] = row[0]
    missing = [n for n in names if n not in found]
    if missing:
        raise ValueError(f"Open Images class names not found in {class_csv.name}: {missing}")
    return found


def filter_pass1(bbox_csv: Path, target_mids: dict[str, str], neg_mids: dict[str, str]) -> tuple[dict, dict]:
    """Stream the bbox CSV. Returns (targets {image_id: [box rows]}, neg_presence {image_id: bitmask})."""
    mid2name = {m: n for n, m in target_mids.items()}
    neg_bit = {m: 1 << i for i, m in enumerate(neg_mids.values())}
    targets: dict[str, list] = defaultdict(list)
    presence: dict[str, int] = defaultdict(int)
    n = 0
    with open(bbox_csv, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        col = {c: i for i, c in enumerate(header)}
        li = col["LabelName"]
        for line in f:
            n += 1
            # cheap pre-filter on the 3rd field before a full split
            p = line.split(",", li + 1)
            label = p[li]
            if label in mid2name:
                t = line.rstrip("\n").split(",")
                targets[t[col["ImageID"]]].append({
                    "label": mid2name[label],
                    "xyxy": [float(t[col["XMin"]]), float(t[col["YMin"]]), float(t[col["XMax"]]), float(t[col["YMax"]])],
                    "group": int(t[col["IsGroupOf"]] or 0) if "IsGroupOf" in col else 0,
                    "depiction": int(t[col["IsDepiction"]] or 0) if "IsDepiction" in col else 0,
                })
            elif label in neg_bit:
                presence[p[0]] |= neg_bit[label]
            if n % 2_000_000 == 0:
                LOG.info("%s: %d M rows scanned, %d sign/light images", bbox_csv.name, n // 1_000_000, len(targets))
    return dict(targets), dict(presence)


def collect_objects(bbox_csv: Path, image_ids: set[str], neg_mids: dict[str, str]) -> dict[str, list]:
    """Pass 2: negative-object boxes of the selected images."""
    mid2name = {m: n for n, m in neg_mids.items()}
    out: dict[str, list] = defaultdict(list)
    with open(bbox_csv, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        col = {c: i for i, c in enumerate(header)}
        li = col["LabelName"]
        for line in f:
            p = line.split(",", li + 1)
            if p[li] in mid2name and p[0] in image_ids:
                t = line.rstrip("\n").split(",")
                out[t[0]].append({"label": mid2name[p[li]],
                                  "xyxy": [float(t[col["XMin"]]), float(t[col["YMin"]]), float(t[col["XMax"]]),
                                           float(t[col["YMax"]])],
                                  "group": int(t[col["IsGroupOf"]] or 0) if "IsGroupOf" in col else 0})
    return dict(out)


def select_images(targets: dict, presence: dict, neg_names: list[str], src: dict, subset: str,
                  rng: random.Random) -> list[dict]:
    """Capped, class-balanced positives + balanced hard-negative images."""
    policy = src.get("group_of_policy", "drop_image")
    drop_dep = bool(src.get("drop_depiction", False))
    cls_map = src["classes"]
    pos: dict[str, list] = {}
    for iid, boxes in targets.items():
        if policy == "drop_image" and any(b["group"] for b in boxes):
            continue
        keep = [b for b in boxes if not (policy == "drop_box" and b["group"]) and not (drop_dep and b["depiction"])]
        if keep:
            pos[iid] = keep
    # round robin over buckets: stop signs (rare) / lights / other signs
    buckets: dict[str, list] = {"stop": [], "light": [], "sign": []}
    for iid in sorted(pos):
        labels = {b["label"] for b in pos[iid]}
        if "Stop sign" in labels:
            buckets["stop"].append(iid)
        elif any(cls_map.get(lab) == "traffic_light" for lab in labels):
            buckets["light"].append(iid)
        else:
            buckets["sign"].append(iid)
    for b in buckets.values():
        rng.shuffle(b)
    cap = int((src.get("max_images") or {}).get(subset, 10 ** 9))
    chosen: list[str] = []
    while len(chosen) < cap and any(buckets.values()):
        for k in ("stop", "light", "sign"):
            if buckets[k] and len(chosen) < cap:
                chosen.append(buckets[k].pop())
    out = [{"id": i, "subset": subset, "role": "pos", "boxes": pos[i]} for i in chosen]
    # hard negatives: images with negative objects and no sign/light/stop box at all (even group/depiction)
    frac = float(src.get("negative_fraction", 0.15))
    n_neg = int(round(len(chosen) * frac / max(1e-9, 1 - frac)))
    per_cat: list[list[str]] = [[] for _ in neg_names]
    for iid in sorted(presence):
        if iid in targets:
            continue
        m = presence[iid]
        for i in range(len(neg_names)):
            if m >> i & 1:
                per_cat[i].append(iid)
    for lst in per_cat:
        rng.shuffle(lst)
    order = sorted(range(len(neg_names)), key=lambda i: len(per_cat[i]))  # rarest category first
    picked: set[str] = set()
    negs: list[str] = []
    while len(negs) < n_neg and any(per_cat[i] for i in order):
        for i in order:
            while per_cat[i] and len(negs) < n_neg:
                iid = per_cat[i].pop()
                if iid not in picked:
                    picked.add(iid)
                    negs.append(iid)
                    break
    out += [{"id": i, "subset": subset, "role": "neg", "boxes": []} for i in negs]
    return out


# ============================================================================ image fetching
_tls = threading.local()


def _session() -> requests.Session:
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
        _tls.s.headers.update(UA)
    return _tls.s


def fetch_image(url: str, dest: Path, retries: int = 5, timeout: int = 30, sleep=time.sleep) -> str | None:
    """Download one image atomically. Returns None on success, else an error string (404 is not retried)."""
    if dest.exists() and dest.stat().st_size > 0:
        return None
    tmp = dest.with_name(dest.name + ".part")
    err = "?"
    for a in range(retries):
        try:
            r = _session().get(url, timeout=timeout)
            if r.status_code == 200 and r.content:
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, dest)
                return None
            err = f"HTTP {r.status_code}"
            if r.status_code in (403, 404):
                return err
        except requests.RequestException as e:
            err = type(e).__name__
        sleep(min(60, 2 ** a))
    return err


def fetch_images(cfg: dict, items: list[dict], img_root: Path, src: dict, notifier: Notifier | None,
                 meta_path: Path) -> dict:
    ncfg = cfg.get("notify", {})
    todo = [it for it in items if not (img_root / it["subset"] / f"{it['id']}.jpg").exists()]
    total = len(items)
    have = total - len(todo)
    LOG.info("Open Images: %d images selected, %d already present, fetching %d", total, have, len(todo))
    pm = ProgressMailer(notifier, "openimages images", meta_path, ncfg.get("download_milestones", [25, 50, 75, 100]),
                        ncfg.get("download_min_interval_s", 300), unit="images")
    pm(have, total)
    failed: dict[str, str] = {}
    threads = max(1, int(cfg["resources"].get("download_threads", 16)))
    retries = int(cfg.get("download", {}).get("image_retries", 5))
    for s in SUBSETS:
        (img_root / s).mkdir(parents=True, exist_ok=True)
    done = have
    with ThreadPoolExecutor(threads) as ex:
        futs = {ex.submit(fetch_image, src["image_url"].format(subset=it["subset"], image_id=it["id"]),
                          img_root / it["subset"] / f"{it['id']}.jpg", retries): it for it in todo}
        for f in as_completed(futs):
            it = futs[f]
            err = f.result()
            if err:
                failed[f"{it['subset']}/{it['id']}"] = err
            done += 1
            if done % 500 == 0:
                LOG.info("Open Images images %d/%d (%d failed)", done, total, len(failed))
            pm(done, total)
    pm(total, total)
    return failed


# ============================================================================ stage entry
def download(cfg: dict, name: str, src: dict, notifier: Notifier | None) -> dict:
    t0 = time.time()
    raw = path(cfg, "raw_dir") / name
    csv_dir = raw / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    done_marker = raw / ".download_done"
    if done_marker.exists():
        return read_json(done_marker, {"status": "cached"}) | {"status": "cached"}
    dcfg = cfg.get("download", {})
    kw = dict(chunk_mb=int(dcfg.get("chunk_mb", 8)), timeout_s=int(dcfg.get("timeout_s", 60)),
              max_retries=int(dcfg.get("max_retries", 50)))

    # ---- 1. class MIDs
    cls_csv = http_download(src["class_descriptions_url"], csv_dir / "class-descriptions-boxable.csv", **kw)
    tnames = list(src["classes"])
    nnames = list(src.get("negative_classes", []))
    tmids = resolve_mids(cls_csv, tnames)
    nmids = resolve_mids(cls_csv, nnames) if nnames else {}
    mids_txt = ", ".join(f"{k}={v}" for k, v in {**tmids, **nmids}.items())
    LOG.info("Open Images MIDs: %s", mids_txt)
    print(f"Open Images MIDs: {mids_txt}", flush=True)
    write_json_atomic(raw / "mids.json", {"targets": tmids, "negatives": nmids})

    rng = random.Random(int(src.get("seed", 42)))
    all_items: list[dict] = []
    stats = {}
    for subset in SUBSETS:
        if subset not in src.get("bbox_csv", {}):
            continue
        sel_path = raw / f"selection_{subset}.jsonl"
        if sel_path.exists():
            items = [json.loads(ln) for ln in sel_path.read_text().splitlines() if ln.strip()]
            LOG.info("%s: selection cached (%d images)", subset, len(items))
        else:
            url = src["bbox_csv"][subset]
            dest = csv_dir / url.rstrip("/").split("/")[-1]
            meta = dest.with_name(dest.name + ".meta.json")
            big = subset == "train"
            if big and notifier and not (read_json(meta, {}) or {}).get("start_mail_sent"):
                t, h = kv_table({"file": dest.name, "url": url, "size": "~2.3 GB"}, "Download started: Open Images CSV")
                notifier.send("download openimages bbox CSV started", t, h)
                write_json_atomic(meta, {**(read_json(meta, {}) or {}), "start_mail_sent": True})
            pm = ProgressMailer(notifier if big else None, f"openimages {dest.name}", meta,
                                cfg["notify"].get("download_milestones", [25, 50, 75, 100]),
                                cfg["notify"].get("download_min_interval_s", 300))
            http_download(url, dest, progress=pm, **kw)
            LOG.info("filtering %s (pass 1)", dest.name)
            targets, presence = filter_pass1(dest, tmids, nmids)
            items = select_images(targets, presence, nnames, src, subset, rng)
            LOG.info("filtering %s (pass 2: negative objects of %d selected images)", dest.name, len(items))
            objs = collect_objects(dest, {it["id"] for it in items}, nmids) if nmids else {}
            for it in items:
                it["objects"] = objs.get(it["id"], [])
            tmp = sel_path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(it) + "\n" for it in items))
            os.replace(tmp, sel_path)
            if subset == "train" and dcfg.get("delete_bbox_csv_after_filter"):
                dest.unlink(missing_ok=True)
        npos = sum(it["role"] == "pos" for it in items)
        stats[subset] = {"positive": npos, "negative": len(items) - npos,
                         "boxes": sum(len(it["boxes"]) for it in items)}
        all_items += items

    # ---- 3. images
    failed = fetch_images(cfg, all_items, raw / "images", src, notifier, raw / "images.meta.json")
    write_json_atomic(raw / "failed_images.json", failed)
    frac = len(failed) / max(1, len(all_items))
    if frac > float(src.get("max_failed_fraction", 0.03)):
        raise RuntimeError(f"{len(failed)} of {len(all_items)} Open Images images could not be fetched "
                           f"({frac:.1%}) - see {raw / 'failed_images.json'}; rerun to retry")
    info = {"status": "downloaded", "mids": {**tmids, **nmids}, "selection": stats, "files": len(all_items) - len(failed),
            "failed": len(failed), "seconds": round(time.time() - t0)}
    write_json_atomic(done_marker, info)
    if notifier:
        rows = {"MIDs": mids_txt, **{f"{k} selection": ", ".join(f"{a}={b}" for a, b in v.items())
                                     for k, v in stats.items()},
                "images fetched": len(all_items) - len(failed), "failed": len(failed),
                "time": fmt_dur(time.time() - t0)}
        t, h = kv_table(rows, "Open Images subset ready")
        notifier.send("openimages subset ready", t, h)
    return info
