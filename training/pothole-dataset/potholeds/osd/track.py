"""GPS track from sparse, noisy OCR fixes: outlier rejection + time interpolation (pure)."""
from __future__ import annotations

import bisect
import math


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _median(v: list[float]) -> float:
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


class GpsTrack:
    """fixes: [(t_s, lat, lon)] in any order. A fix is an outlier when it is farther than
    `max_speed_ms * |dt| + slack_m` from the median of its `k` neighbours on each side."""

    def __init__(self, fixes: list[tuple[float, float, float]], *, k: int = 3, max_speed_ms: float = 40.0,
                 slack_m: float = 150.0, max_gap_s: float = 30.0):
        fx = sorted((float(t), float(a), float(b)) for t, a, b in fixes if a is not None and b is not None)
        self.max_gap_s = max_gap_s
        keep = []
        for i, (t, lat, lon) in enumerate(fx):
            nb = fx[max(0, i - k):i] + fx[i + 1:i + 1 + k]
            if len(nb) < 2:
                keep.append((t, lat, lon))
                continue
            mlat, mlon = _median([n[1] for n in nb]), _median([n[2] for n in nb])
            mt = _median([n[0] for n in nb])
            if haversine_m(lat, lon, mlat, mlon) <= max_speed_ms * abs(t - mt) + slack_m:
                keep.append((t, lat, lon))
        self.fixes = keep
        self.rejected = len(fx) - len(keep)
        self._t = [f[0] for f in keep]

    def __len__(self) -> int:
        return len(self.fixes)

    def at(self, t: float) -> tuple[float, float, str] | None:
        """(lat, lon, 'fix'|'interp'|'hold') or None when no fix within max_gap_s."""
        if not self.fixes:
            return None
        i = bisect.bisect_left(self._t, t)
        if i < len(self._t) and abs(self._t[i] - t) < 1e-6:
            f = self.fixes[i]
            return f[1], f[2], "fix"
        if 0 < i < len(self._t):
            a, b = self.fixes[i - 1], self.fixes[i]
            if b[0] - a[0] <= 2 * self.max_gap_s:
                w = (t - a[0]) / (b[0] - a[0])
                return round(a[1] + w * (b[1] - a[1]), 6), round(a[2] + w * (b[2] - a[2]), 6), "interp"
        j = 0 if i == 0 else len(self._t) - 1 if i >= len(self._t) else (i - 1 if t - self._t[i - 1] < self._t[i] - t else i)
        if abs(self._t[j] - t) <= self.max_gap_s:
            f = self.fixes[j]
            return f[1], f[2], "hold"
        return None
