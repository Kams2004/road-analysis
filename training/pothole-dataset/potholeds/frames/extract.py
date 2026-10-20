"""`extract`: JPEG frames from degraded zones (+ clean-road negatives), deduplicated (container side).

Output: work/frames/<stem>.jpg + work/frames/frames.csv (one row per frame, metadata incl. GPS).
"""
from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path

from ..common.io import read_json, read_jsonl, write_csv, write_json
from ..common.paths import frame_stem
from ..common.video import Video
from ..osd.track import GpsTrack
from .dedup import Deduper, dhash

LOG = logging.getLogger("potholeds.extract")
FIELDS = ["stem", "file", "video_id", "video", "source_path", "kind", "seg", "t", "frame", "width", "height",
          "lat", "lon", "speed", "zone_score", "hash_dist"]


def zone_times(z: dict, every: float, pad: float) -> list[float]:
    t, out = max(0.0, z["t_start"] - pad), []
    while t <= z["t_end"] + pad + 1e-6:
        out.append(round(t, 2))
        t += every
    return out


def neg_candidates(clean: list[dict], every: float) -> list[tuple[int, float]]:
    out = []
    for c in clean:
        t = c["t_start"]
        while t <= c["t_end"]:
            out.append((c["seg"], round(t, 2)))
            t += every
    return out


def _gps_for(samples: list[dict]):
    tr = GpsTrack([(s["t"], s["lat"], s["lon"]) for s in samples if s.get("lat") is not None
                   and s.get("gps_src") in ("fix", "interp", "hold")])
    sp = [(s["t"], s["speed"]) for s in samples if s.get("speed") is not None]

    def at(t):
        g = tr.at(t)
        speed = min(sp, key=lambda x: abs(x[0] - t))[1] if sp else None
        return (g[0], g[1], speed) if g else (None, None, speed)
    return at


def run(work: Path, *, every: float = 1.5, pad: float = 1.0, neg_fraction: float = 0.2, neg_every: float = 4.0,
        max_dist: int = 24, videos: list[str] | None = None, max_per_zone: int = 40, seed: int = 0,
        quality: int = 95, clean_out: bool = True) -> dict:
    import cv2

    scan_dir, out = work / "scan", work / "frames"
    if clean_out and out.exists():
        for p in out.glob("*.jpg"):
            p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    scans = []
    for zf in sorted(scan_dir.glob("*/zones.json")):
        d = read_json(zf, {})
        m = d.get("meta", {})
        if m.get("status") != "scanned":
            continue
        if videos and m["video_id"] not in videos and m["video"] not in videos:
            continue
        src = m.get("source_path")
        cpath = m.get("container_path") or src
        d["dir"] = zf.parent
        d["path"] = cpath
        scans.append(d)
    rows, stats = [], {"zone_frames": 0, "neg_frames": 0, "dup_skipped": 0, "videos": 0}

    def save(v, d, kind, seg, t, ded, at, score):
        f = v.at(t)
        if f is None:
            return False
        ok, dist = ded.check(dhash(f))
        if not ok:
            stats["dup_skipped"] += 1
            return False
        m = d["meta"]
        stem = frame_stem(m["video_id"], kind, seg, t)
        cv2.imwrite(str(out / f"{stem}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, quality])
        lat, lon, speed = at(t)
        rows.append({"stem": stem, "file": f"{stem}.jpg", "video_id": m["video_id"], "video": m["video"],
                     "source_path": m.get("source_path"), "kind": "zone" if kind == "z" else "negative", "seg": seg,
                     "t": t, "frame": int(round(t * v.fps)), "width": f.shape[1], "height": f.shape[0],
                     "lat": lat, "lon": lon, "speed": speed, "zone_score": score,
                     "hash_dist": dist if dist < 10**6 else ""})
        return True

    opened = {}

    def video_of(d):
        k = str(d["dir"])
        if k not in opened:
            opened[k] = (Video(resolve_video(d)), _gps_for(read_jsonl(d["dir"] / "timeline.jsonl")))
        return opened[k]

    # 1) zone frames
    for d in scans:
        if not d["zones"]:
            continue
        v, at = video_of(d)
        stats["videos"] += 1
        for z in d["zones"]:
            ded = Deduper(max_dist)
            ts = zone_times(z, every, pad)
            if len(ts) > max_per_zone:          # long zones: spread evenly
                k = len(ts) / max_per_zone
                ts = [ts[int(i * k)] for i in range(max_per_zone)]
            n = sum(save(v, d, "z", z["zone"], t, ded, at, z["score"]) for t in ts)
            stats["zone_frames"] += n
            LOG.info("%s zone %d: %d frames", d["meta"]["video"], z["zone"], n)
    # 2) negatives: budget = neg_fraction of the total, drawn from every scanned video (good roads too)
    budget = int(round(stats["zone_frames"] * neg_fraction / max(1e-9, 1 - neg_fraction)))
    cands = []
    for d in scans:
        for seg, t in neg_candidates(d.get("clean", []), neg_every):
            cands.append((d, seg, t))
    rng = random.Random(seed)
    rng.shuffle(cands)
    # round-robin over videos so one long good-road video does not provide every negative
    by_vid: dict[str, list] = {}
    for c in cands:
        by_vid.setdefault(c[0]["meta"]["video_id"], []).append(c)
    order = []
    while any(by_vid.values()):
        for k in sorted(by_vid):
            if by_vid[k]:
                order.append(by_vid[k].pop())
    neg_ded: dict[str, Deduper] = {}
    for d, seg, t in order:
        if stats["neg_frames"] >= budget:
            break
        v, at = video_of(d)
        ded = neg_ded.setdefault(d["meta"]["video_id"], Deduper(max_dist, memory=50))
        stats["neg_frames"] += int(save(v, d, "n", seg, t, ded, at, None))
    for v, _ in opened.values():
        v.close()
    rows.sort(key=lambda r: r["stem"])
    write_csv(out / "frames.csv", rows, FIELDS)
    stats.update(total=len(rows), neg_budget=budget, params={"every": every, "pad": pad, "neg_fraction": neg_fraction,
                                                             "neg_every": neg_every, "max_dist": max_dist})
    write_json(out / "extract_summary.json", stats)
    LOG.info("extract: %s", stats)
    return stats


def resolve_video(d: dict) -> str:
    """Video path usable here: the container mount (if any) or the recorded source path."""
    for k in ("container_path", "path", "source_path"):
        p = d.get(k) or d["meta"].get(k)
        if p and Path(p).exists():
            return p
    raise FileNotFoundError(f"video of {d['meta']['video']} not found - pass it again: extract --video PATH")
