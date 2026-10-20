"""Degraded-zone detection from a per-frame timeline (pure).

A sample = one analysed frame: {"t": seconds, "hits": kept boxes, "pmax": max P of kept boxes,
"psum": sum P, "raw": on-road detector boxes before the classifier, "lat"/"lon"/"speed" (optional)}.
A sliding window (default 10 s, centred on every sample) is *degraded* when it holds at least
`min_hit_frames` frames with a kept box AND hit frames / frames >= `min_hit_ratio`. The spans of degraded
windows are merged (gap <= merge_gap_s), trimmed to the first / last hit frame, and short ones dropped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ZoneParams:
    window_s: float = 10.0
    min_hit_frames: int = 3
    min_hit_ratio: float = 0.25
    merge_gap_s: float = 6.0
    min_zone_s: float = 2.0       # after trimming to the first/last hit frame
    clean_margin_s: float = 8.0   # negatives must be at least this far from any zone / raw detection
    clean_min_s: float = 6.0      # minimum length of a clean segment

    def to_dict(self) -> dict:
        return asdict(self)


def _hit(s: dict) -> bool:
    return int(s.get("hits", 0)) > 0


def degraded_spans(samples: list[dict], p: ZoneParams) -> list[tuple[float, float]]:
    """Spans [t0, t1] covered by degraded windows (unmerged, sorted)."""
    ss = sorted(samples, key=lambda s: s["t"])
    ts = [s["t"] for s in ss]
    hits = [1 if _hit(s) else 0 for s in ss]
    pref = [0]
    for h in hits:
        pref.append(pref[-1] + h)
    spans = []
    half = p.window_s / 2
    lo = hi = 0
    n = len(ss)
    for i in range(n):
        while lo < n and ts[lo] < ts[i] - half:
            lo += 1
        while hi < n and ts[hi] < ts[i] + half:      # half-open window [t - W/2, t + W/2)
            hi += 1
        cnt, nh = hi - lo, pref[hi] - pref[lo]
        if cnt and nh >= p.min_hit_frames and nh / cnt >= p.min_hit_ratio:
            spans.append((ts[lo], ts[hi - 1]))
    return spans


def merge_spans(spans: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def find_zones(samples: list[dict], p: ZoneParams | None = None) -> list[dict]:
    """Merged degraded zones with stats, in time order, ids 1..n."""
    p = p or ZoneParams()
    ss = sorted(samples, key=lambda s: s["t"])
    zones = []
    for a, b in merge_spans(degraded_spans(ss, p), p.merge_gap_s):
        inside = [s for s in ss if a <= s["t"] <= b]
        hit_ts = [s["t"] for s in inside if _hit(s)]
        if not hit_ts:
            continue
        t0, t1 = min(hit_ts), max(hit_ts)
        if t1 - t0 < p.min_zone_s:
            continue
        zs = [s for s in inside if t0 <= s["t"] <= t1]
        hit_s = [s for s in zs if _hit(s)]
        n_boxes = sum(int(s.get("hits", 0)) for s in zs)
        mean_p = sum(float(s.get("psum", 0.0)) for s in hit_s) / max(1, n_boxes)
        ratio = len(hit_s) / max(1, len(zs))
        dur = t1 - t0
        gps = [(s["t"], s["lat"], s["lon"]) for s in zs if s.get("lat") is not None and s.get("lon") is not None]
        speeds = [float(s["speed"]) for s in zs if s.get("speed") is not None]
        best = max(hit_s, key=lambda s: (float(s.get("pmax", 0.0)), int(s.get("hits", 0))))
        zones.append({
            "zone": len(zones) + 1, "t_start": round(t0, 2), "t_end": round(t1, 2), "duration_s": round(dur, 1),
            "frames": len(zs), "hit_frames": len(hit_s), "boxes": n_boxes, "hit_ratio": round(ratio, 3),
            "mean_p": round(mean_p, 3), "max_p": round(max(float(s.get("pmax", 0.0)) for s in hit_s), 3),
            "boxes_per_min": round(60.0 * n_boxes / max(dur, 1.0), 1),
            "score": round(ratio * mean_p, 3),
            "lat_start": gps[0][1] if gps else None, "lon_start": gps[0][2] if gps else None,
            "lat_end": gps[-1][1] if gps else None, "lon_end": gps[-1][2] if gps else None,
            "path": [[round(g[2], 6), round(g[1], 6)] for g in gps],      # GeoJSON order lon, lat
            "mean_speed_kmh": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "best_t": best["t"],
            "thumb_ts": thumb_times(hit_s, 3),
        })
    return zones


def thumb_times(hit_samples: list[dict], n: int) -> list[float]:
    """Up to n representative hit frames: best P first, then spread over the zone."""
    if not hit_samples:
        return []
    by_p = sorted(hit_samples, key=lambda s: -float(s.get("pmax", 0.0)))
    picked = [by_p[0]["t"]]
    srt = sorted(hit_samples, key=lambda s: s["t"])
    for q in (0.2, 0.8, 0.5):
        if len(picked) >= n:
            break
        t = srt[min(len(srt) - 1, int(q * len(srt)))]["t"]
        if all(abs(t - x) >= 1.0 for x in picked):
            picked.append(t)
    return sorted(picked)


def clean_segments(samples: list[dict], zones: list[dict], p: ZoneParams | None = None,
                   min_speed_kmh: float = 5.0) -> list[dict]:
    """Stretches of road with no raw on-road detection and far from any zone (negative candidates).
    Frames with a known speed below min_speed_kmh are excluded (parked = identical frames)."""
    p = p or ZoneParams()
    ss = sorted(samples, key=lambda s: s["t"])
    bad = [(z["t_start"] - p.clean_margin_s, z["t_end"] + p.clean_margin_s) for z in zones]
    bad += [(s["t"] - p.clean_margin_s, s["t"] + p.clean_margin_s) for s in ss
            if int(s.get("raw", s.get("hits", 0))) > 0]
    bad = merge_spans(bad, 0.0)

    def ok(s):
        if s.get("speed") is not None and float(s["speed"]) < min_speed_kmh:
            return False
        return not any(a <= s["t"] <= b for a, b in bad)

    segs, cur = [], []
    for s in ss:
        if ok(s):
            cur.append(s["t"])
        else:
            if cur:
                segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    out = []
    for c in segs:
        if c[-1] - c[0] >= p.clean_min_s:
            out.append({"seg": len(out) + 1, "t_start": c[0], "t_end": c[-1], "duration_s": round(c[-1] - c[0], 1)})
    return out


def zone_of(t: float, zones: list[dict]) -> int | None:
    for z in zones:
        if z["t_start"] <= t <= z["t_end"]:
            return z["zone"]
    return None
