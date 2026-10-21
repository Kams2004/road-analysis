"""Pure OSD text parsing for dashcam overlays (burned-in text) — thin wrapper over `layouts`.

`layouts.py` is a verbatim copy of backend/app/modules/m05_ai_detection/osd_layouts.py (the
API's parser: equipment profiles `total`, `besafe`, `ola_energy`, tolerant GPS / date-time /
plate parsing, auto-detection scoring) — keep both identical (see docs/OSD-LAYOUTS.md).
This module keeps the kit's historical API:
  TOTAL row 1: '24/04/2026 08:38:00[ACC:ON]' (left) | '0515.8983,N,01013.7303,E,000KM/H' (right)
  Besafe:      '0348.2130,N,01014.8332,E,051KM/H ACC:ON' (top) | '20-10-2026 14:29:42' (bottom)
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from . import layouts as L
from .layouts import CAMEROON_BOX, fix_separators, in_box, nmea_to_decimal, norm, parse_speed  # noqa: F401

# ROI ratios (x0, y0, x1, y1) of the `total` layout (historical names)
_TOTAL = {r.field: r.box for r in L.effective_profiles()["total"].rois}
ROI_DATETIME = _TOTAL["date_time"]
ROI_GPS = _TOTAL["gps"]


def parse_gps_text(raw: str, box: tuple | None = None) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """NMEA-like OSD text -> (lat, lon, speed_kmh) or (None, None, None)."""
    return L.parse_gps_text(raw, box)


def parse_partial(raw: str, box: tuple | None = None) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Lat and lon found independently (when the full pattern does not match)."""
    return L.parse_partial(raw, box)


def parse_datetime(text: str) -> Optional[datetime]:
    return L.parse_datetime(text or "")


def looks_like_osd(gps_text: str, dt_text: str = "") -> bool:
    """True when the overlay text is recognisably a dashcam OSD (any of: GPS fix, speed, date)."""
    t = norm(gps_text or "") + " " + norm(dt_text or "")
    if parse_gps_text(gps_text or "")[0] is not None:
        return True
    if re.search(r"\d\s*KM/?H", t):
        return True
    if L.parse_datetime(gps_text or "") or L.parse_datetime(dt_text or ""):
        return True
    return bool(re.search(r"\d{3,5}[.,]\d{3,4}\W{0,2}[NSEW]", t))
