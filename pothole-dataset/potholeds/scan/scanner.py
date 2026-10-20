"""`scan`: sampled-frame analysis of one dashcam video (container side).

Writes work/scan/<video_id>/{meta.json, timeline.jsonl, zones.json, thumbs/*.jpg}.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from ..common.io import write_json
from ..common.paths import fmt_t, host_path, video_id
from ..common.video import Video
from ..detect.models import PotholeModels, kept
from ..detect.rules import KEPT
from ..osd.reader import OsdReader
from ..osd.track import GpsTrack
from .zones import ZoneParams, clean_segments, find_zones

LOG = logging.getLogger("potholeds.scan")


def road_like(frame) -> bool:
    """Cheap scene check: the lower-centre patch of a dashcam frame is road (asphalt grey or laterite),
    i.e. not saturated, not blank-white, not black, with some texture."""
    import cv2

    h, w = frame.shape[:2]
    patch = frame[int(0.62 * h):int(0.95 * h), int(0.30 * w):int(0.70 * w)]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    s, v = float(hsv[..., 1].mean()), float(hsv[..., 2].mean())
    std = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std())
    return s < 110 and 35 < v < 225 and 4 < std < 70


def precheck(vid: Video, osd: OsdReader, n: int = 8) -> dict:
    """Is this a CAMTRACK road video? Orientation, OSD presence and road-likeness on n spread frames."""
    info = {"portrait": vid.H > vid.W, "probes": 0, "osd_frames": 0, "road_frames": 0, "first_datetime": None}
    if info["portrait"]:
        return info
    dur = vid.duration or 60.0
    for k in range(n):
        f = vid.at(dur * (k + 0.5) / n)
        if f is None:
            continue
        info["probes"] += 1
        pr = osd.probe(f)
        info["osd_frames"] += int(pr["osd"])
        info["road_frames"] += int(road_like(f))
        info["first_datetime"] = info["first_datetime"] or pr["datetime"]
    return info


def skip_reason(pc: dict, *, osd_enabled: bool, min_ratio: float = 0.5, min_road: float = 0.25) -> str | None:
    """Portrait -> skip. No CAMTRACK OSD on most probes -> skip (the road-likeness heuristic alone is not
    reliable: indoor fashion clips pass it). OSD but almost no road-like frame (camera covered, garage) -> skip.
    Non-CAMTRACK road videos (no OSD): use --force (or --no-ocr, which only checks road-likeness)."""
    if pc["portrait"]:
        return "portrait video (phone screen recording?)"
    if not pc["probes"]:
        return "no readable frames"
    osd_r = pc["osd_frames"] / pc["probes"]
    road_r = pc["road_frames"] / pc["probes"]
    if osd_enabled and osd_r < min_ratio:
        return f"no CAMTRACK OSD ({pc['osd_frames']}/{pc['probes']} probes; road-like {pc['road_frames']}/{pc['probes']})"
    if road_r < (min_road if osd_enabled else min_ratio):
        return f"few road-like frames ({pc['road_frames']}/{pc['probes']})"
    return None


def scan_video(path: str, out_root: Path, models: PotholeModels, osd: OsdReader, *, step: float = 1.0,
               ocr_every: float = 2.0, zp: ZoneParams | None = None, force: bool = False,
               start: float = 0.0, seconds: float = 0.0, thumbs: bool = True, display_name: str | None = None) -> dict:
    zp = zp or ZoneParams()
    name = display_name or Path(path).name
    vid_id = video_id(name, Path(path).stat().st_size)
    out = out_root / vid_id
    out.mkdir(parents=True, exist_ok=True)
    v = Video(path)
    meta = {"video_id": vid_id, "video": name, "source_path": host_path(path),
            "fps": v.fps, "frames": v.frames, "width": v.W, "height": v.H, "proc_width": v.PW,
            "proc_height": v.PH, "duration_s": round(v.duration, 1), "step_s": step, "ocr_every_s": ocr_every,
            "models": models.version, "rules": models.rules.to_dict(), "zone_params": zp.to_dict(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    pc = precheck(v, osd)
    meta["precheck"] = pc
    reason = skip_reason(pc, osd_enabled=osd.enabled)
    if reason and not force:
        meta.update(status="skipped", skip_reason=reason)
        write_json(out / "meta.json", meta)
        write_json(out / "zones.json", {"meta": meta, "zones": [], "clean": []})
        LOG.warning("%s: SKIPPED - %s", name, reason)
        v.close()
        return meta
    t0 = time.time()
    samples, fixes, speeds = [], [], []
    last_ocr = -1e9
    part = out / "timeline.jsonl.part"
    end = (start + seconds) if seconds else None
    with open(part, "w") as tl:
        tm = {"decode": 0.0, "detect": 0.0, "ocr": 0.0}
        tick = time.time()
        for t, fi, frame in v.sample(step, start, end):
            tm["decode"] += time.time() - tick
            tick = time.time()
            boxes = models.analyze(frame)
            tm["detect"] += time.time() - tick
            kb = kept(boxes)
            s = {"t": round(t, 2), "frame": fi, "hits": len(kb),
                 "raw": sum(1 for b in boxes if b["decision"] != "off_road"),
                 "pmax": max((b["p"] for b in kb), default=0.0), "psum": round(sum(b["p"] for b in kb), 4),
                 "boxes": boxes}
            if osd.enabled and t - last_ocr >= ocr_every:
                last_ocr = t
                tick = time.time()
                g = osd.gps(frame)
                tm["ocr"] += time.time() - tick
                s["ocr"] = g["text"]
                if g["lat"] is not None:
                    fixes.append((s["t"], g["lat"], g["lon"]))
                if g["speed"] is not None:
                    speeds.append((s["t"], g["speed"]))
            samples.append(s)
            tl.write(json.dumps(s) + "\n")
            n = len(samples)
            tick = time.time()
            if n % 100 == 0:
                el = time.time() - t0
                tot = ((end or v.duration) - start) / step
                LOG.info("%s %s / %s  %d frames  %.0f s elapsed, ~%.0f s left  hits=%d gps_fixes=%d", name,
                         fmt_t(t), fmt_t(v.duration), n, el, el / n * max(0, tot - n),
                         sum(1 for x in samples if x["hits"]), len(fixes))
                LOG.info("time per frame: %s", {k: round(v / n, 3) for k, v in tm.items()})
    track = GpsTrack(fixes)
    speeds = median_filter(speeds)
    si = 0
    for s in samples:
        g = track.at(s["t"])
        s["lat"], s["lon"], s["gps_src"] = (g if g else (None, None, None))
        while si + 1 < len(speeds) and abs(speeds[si + 1][0] - s["t"]) <= abs(speeds[si][0] - s["t"]):
            si += 1
        s["speed"] = speeds[si][1] if speeds and abs(speeds[si][0] - s["t"]) <= max(3.0, ocr_every * 1.5) else None
    with open(out / "timeline.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    part.unlink(missing_ok=True)
    zones = find_zones(samples, zp)
    clean = clean_segments(samples, zones, zp)
    meta.update(status="scanned", seconds=round(time.time() - t0), samples=len(samples),
                seconds_per_frame={k: round(v / max(1, len(samples)), 3) for k, v in tm.items()},
                hit_frames=sum(1 for s in samples if s["hits"]), kept_boxes=sum(s["hits"] for s in samples),
                gps_fixes=len(track), gps_rejected=track.rejected, ocr_reads=sum(1 for s in samples if "ocr" in s),
                zones=len(zones), zone_seconds=round(sum(z["duration_s"] for z in zones), 1),
                clean_segments=len(clean), clean_seconds=round(sum(c["duration_s"] for c in clean), 1))
    if thumbs and zones:
        make_thumbs(v, samples, zones, out / "thumbs")
    v.close()
    write_json(out / "meta.json", meta)
    write_json(out / "zones.json", {"meta": meta, "zones": zones, "clean": clean})
    LOG.info("%s: %d zones (%.0f s), %d clean segments, %d GPS fixes, in %d s", name, len(zones),
             meta["zone_seconds"], len(clean), len(track), meta["seconds"])
    return meta


def median_filter(series: list[tuple[float, float]], k: int = 2) -> list[tuple[float, float]]:
    """Median of each reading with its k neighbours on each side (OCR speed misreads)."""
    out = []
    for i, (t, _) in enumerate(series):
        win = sorted(v for _, v in series[max(0, i - k):i + k + 1])
        out.append((t, win[len(win) // 2]))
    return out


def draw_boxes(frame, boxes: list[dict]):
    import cv2

    img = frame.copy()
    for b in boxes:
        p1, p2 = (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"]))
        if b["decision"] == KEPT:
            col = (0, 200, 0) if b["p"] >= 0.5 else (0, 165, 255)
            cv2.rectangle(img, p1, p2, col, 2)
            txt = f"P={b['p']:.2f}"
        else:
            col = (150, 150, 150)
            cv2.rectangle(img, p1, p2, col, 1)
            txt = b["decision"]
        cv2.putText(img, txt, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, txt, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return img


def make_thumbs(v: Video, samples: list[dict], zones: list[dict], out: Path, width: int = 400) -> None:
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    by_t = {s["t"]: s for s in samples}
    for z in zones:
        z["thumbs"] = []
        for t in z["thumb_ts"]:
            s = by_t.get(t)
            f = v.at(t)
            if f is None or s is None:
                continue
            img = draw_boxes(f, s["boxes"])
            h = int(img.shape[0] * width / img.shape[1])
            name = f"z{z['zone']:03d}_t{int(t * 1000):08d}.jpg"
            cv2.imwrite(str(out / name), cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            z["thumbs"].append(f"thumbs/{name}")
