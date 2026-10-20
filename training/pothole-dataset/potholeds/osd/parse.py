"""Pure OSD text parsing for CAMTRACK dashcam overlays (720x576, burned-in text).

Adapted (copied, then extended) from backend/app/services/osd_parser.py so the kit stays standalone:
  row 1: '24/04/2026 08:38:00[ACC:ON]' (left)  |  '0515.8983,N,01013.7303,E,000KM/H' (right, NMEA ddmm.mmmm)
Extensions over the API version: a missing decimal dot is restored ('05156127N' -> '0515.6127,N'), and a
plausibility box can be passed to reject OCR garbage outside the area of interest.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

# ROI ratios (x0, y0, x1, y1) of the 720x576 frame - identical to the API
ROI_DATETIME = (0.00, 0.035, 0.50, 0.100)
ROI_GPS = (0.45, 0.035, 1.00, 0.100)

_GPS_RE = re.compile(
    r"(\d{3,4}[.,]\s*\d{4})\s*[,\s]?\s*([NS])"
    r"\s*[,\s]?\s*(\d{4,5}[.,]\s*\d{4})\s*[,\s]?\s*([EW06CGO])",
    re.IGNORECASE,
)
_LAT_RE = re.compile(r"(\d{3,4}[.,]\d{4})\s*[,\s]?\s*([NS])", re.IGNORECASE)
_LON_RE = re.compile(r"(\d{4,5}[.,]\d{4})\s*[,\s]?\s*([EW])", re.IGNORECASE)
_SPEED_RE = re.compile(r"(?<!\d)(\d{3})\s*K?M/?H", re.IGNORECASE)   # OSD speed is zero-padded: 016KM/H
_DATE_RE = re.compile(r"(\d{2}[/\-]\d{2}[/\-]\d{4})\s*(\d{2}:\d{2}:\d{2})")

# Cameroon (with margin) - fixes outside are OCR garbage
CAMEROON_BOX = (1.0, 13.5, 8.0, 16.5)   # lat_min, lat_max, lon_min, lon_max


def norm(text: str) -> str:
    """OCR normalisation (API rules + restore a dropped decimal dot)."""
    text = text.upper().strip()
    text = re.sub(r"[OQ](?=\d)", "0", text)
    text = re.sub(r"(?<=\d)[OQ]", "0", text)
    text = re.sub(r"(?<=\d)[|I](?=\d)", "1", text)
    text = re.sub(r"\bS(?=\d)", "0", text)
    text = re.sub(r"(\d)S([.,\d])", r"\g<1>5\2", text)
    text = re.sub(r"(\d{4}),(\d{3,4})\b", r"\1.\2", text)
    text = re.sub(r"(\d)\s+(\d)", r"\1\2", text)
    text = re.sub(r"(\d[.,])\s+(\d)", r"\1\2", text)
    # dropped decimal dot: 8 digits before N/S (ddmm mmmm), 9 digits before E/W (dddmm mmmm)
    text = re.sub(r"(?<![\d.,])(\d{4})(\d{4})(?=[.,\s]*[NS])", r"\1.\2", text)
    text = re.sub(r"(?<![\d.,])(\d{5})(\d{4})(?=[.,\s]*[EW])", r"\1.\2", text)
    text = re.sub(r"\b(\d{4}[.,]\d{3,4})\s*,\s*([EW])", r"0\1,\2", text)
    return text


def fix_separators(raw: str) -> str:
    """Dots or nothing used as field separators -> commas (decimal dots untouched)."""
    r = re.sub(r"(?<=\d)\.(?=[A-Za-z])", ",", raw)
    r = re.sub(r"(?<=[A-Za-z])\.(?=[\dA-Za-z])", ",", r)
    r = re.sub(r"(\d)([NS])(\d)", r"\1,\2,\3", r)
    r = re.sub(r"(\d)([EW])(\d)", r"\1,\2,\3", r)
    return r


def nmea_to_decimal(value: str, direction: str) -> float:
    v = float(value)
    deg = int(v / 100)
    dec = deg + (v - deg * 100) / 60.0
    return round(-dec if direction.upper() in ("S", "W") else dec, 6)


def _pad(lat_str: str, lon_str: str) -> tuple[str, str]:
    lat_str = lat_str.replace(",", ".").replace(" ", "")
    lon_str = lon_str.replace(",", ".").replace(" ", "")
    if len(lat_str.split(".")[0]) == 3:
        lat_str = "0" + lat_str
    if len(lon_str.split(".")[0]) == 4:
        lon_str = "0" + lon_str
    return lat_str, lon_str


def in_box(lat: float, lon: float, box: tuple | None) -> bool:
    if box is None:
        return True
    return box[0] <= lat <= box[1] and box[2] <= lon <= box[3]


def parse_speed(text: str) -> Optional[float]:
    m = _SPEED_RE.search(norm(text))
    if m and 0 <= float(m.group(1)) <= 200:
        return float(m.group(1))
    return None


def parse_gps_text(raw: str, box: tuple | None = None) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """NMEA-like OSD text -> (lat, lon, speed_kmh) or (None, None, None)."""
    if not raw:
        return None, None, None
    m = None
    text = ""
    for cand in (fix_separators(raw), raw, fix_separators(norm(raw))):
        text = norm(cand)
        m = _GPS_RE.search(text)
        if m:
            break
    if not m:
        return None, None, None
    try:
        lon_dir = m.group(4).upper()
        lon_dir = lon_dir if lon_dir in ("E", "W") else "E"
        lat_str, lon_str = _pad(m.group(1), m.group(3))
        if int(float(lat_str.split(".")[0]) / 100) > 90 or int(float(lon_str.split(".")[0]) / 100) > 180:
            return None, None, None
        # minutes must be < 60
        if float(lat_str) % 100 >= 60 or float(lon_str) % 100 >= 60:
            return None, None, None
        lat = nmea_to_decimal(lat_str, m.group(2))
        lon = nmea_to_decimal(lon_str, lon_dir)
        if not in_box(lat, lon, box):
            return None, None, None
        return lat, lon, parse_speed(text)
    except (ValueError, IndexError):
        return None, None, None


def parse_partial(raw: str, box: tuple | None = None) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Lat and lon found independently (when the full pattern does not match)."""
    text = norm(fix_separators(raw or ""))
    lat = lon = None
    m = _LAT_RE.search(text)
    if m:
        s, _ = _pad(m.group(1), "00000.0000")
        try:
            lat = nmea_to_decimal(s, m.group(2))
        except ValueError:
            lat = None
    m = _LON_RE.search(text)
    if m:
        _, s = _pad("0000.0000", m.group(1))
        d = m.group(2).upper()
        try:
            lon = nmea_to_decimal(s, d if d in ("E", "W") else "E")
        except ValueError:
            lon = None
    if lat is not None and lon is not None and not in_box(lat, lon, box):
        return None, None, parse_speed(text)
    return lat, lon, parse_speed(text)


def parse_datetime(text: str) -> Optional[datetime]:
    m = _DATE_RE.search(norm(text or ""))
    if m:
        try:
            ts = datetime.strptime(f"{m.group(1).replace('-', '/')} {m.group(2)}", "%d/%m/%Y %H:%M:%S")
            if 2000 <= ts.year <= 2100:
                return ts
        except ValueError:
            pass
    return None


def looks_like_osd(gps_text: str, dt_text: str = "") -> bool:
    """True when the overlay text is recognisably a CAMTRACK OSD (any of: GPS fix, speed, date)."""
    t = norm(gps_text or "") + " " + norm(dt_text or "")
    if parse_gps_text(gps_text or "")[0] is not None:
        return True
    if re.search(r"\d\s*KM/?H", t):
        return True
    if _DATE_RE.search(t):
        return True
    return bool(re.search(r"\d{3,5}[.,]\d{3,4}\W{0,2}[NSEW]", t))
