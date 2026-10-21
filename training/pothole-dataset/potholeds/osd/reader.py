"""OSD reading with PaddleOCR (container side). The OCR engine is the one of the API image (PaddleOCR
2.8, en PP-OCRv3 det + PP-OCRv4 rec, ~16 MB of models cached under work/cache/home/.paddleocr).
Cost: ~0.1 s per ROI on 4 CPUs, so the scanner reads the OSD only every few seconds and interpolates.

The overlay layout (equipment profile of `layouts`: `total`, `besafe`, `ola_energy`) is detected on
the first frames with content (most valid GPS + date-time parses), or forced with `layout=`. When a
region does not parse, it is re-read on a 2x upscale, then on colour-transition variants (per-channel
max, inverted) — the overlay text colour changes with the scene."""
from __future__ import annotations

import logging
import os

from . import layouts as L
from .parse import CAMEROON_BOX, looks_like_osd, parse_datetime, parse_gps_text, parse_partial

LOG = logging.getLogger("potholeds.osd")


def crop_roi(frame, roi):
    h, w = frame.shape[:2]
    return frame[max(0, int(roi[1] * h)):min(h, int(roi[3] * h)), max(0, int(roi[0] * w)):min(w, int(roi[2] * w))]


class OsdReader:
    PROBE_FRAMES = 3

    def __init__(self, enabled: bool = True, box: tuple | None = CAMEROON_BOX, layout: str = "auto"):
        self.enabled, self.box, self.engine = enabled, box, None
        self.profiles = L.effective_profiles()
        name = L.resolve_name(layout, self.profiles)
        self.profile = self.profiles[name] if name else None
        self.detector = L.LayoutDetector([n for n, p in self.profiles.items() if p.detect])
        if enabled:
            try:
                os.environ.setdefault("PPOCR_LOGGING_LEVEL", "ERROR")
                logging.getLogger("ppocr").setLevel(logging.WARNING)
                from paddleocr import PaddleOCR

                self.engine = PaddleOCR(use_angle_cls=False, lang="en", show_log=False,
                                        cpu_threads=int(os.environ.get("POTHOLEDS_OCR_THREADS", "2")))
            except Exception as e:  # noqa: BLE001
                LOG.warning("PaddleOCR unavailable (%s) - no GPS will be read", e)
                self.enabled = False

    @property
    def layout(self) -> str | None:
        return self.profile.name if self.profile else None

    def _ocr(self, img, variant: str | None = None) -> str:
        import cv2

        if img is None or img.size == 0 or self.engine is None:
            return ""
        if variant:
            img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            if variant == "chmax" and img.ndim == 3:
                img = cv2.cvtColor(img.max(axis=2), cv2.COLOR_GRAY2BGR)
            elif variant == "inv":
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                img = cv2.cvtColor(255 - g, cv2.COLOR_GRAY2BGR)
        img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        try:
            r = self.engine.ocr(img, cls=False)
        except Exception:  # noqa: BLE001
            return ""
        if not r or not r[0]:
            return ""
        return " ".join(ln[1][0] for ln in r[0] if ln and ln[1][0].strip()).upper().strip()

    def _roi(self, kind: str):
        p = self.profile or self.profiles["total"]
        return next((r.box for r in p.rois if r.field == kind), None)

    def _detect(self, frame) -> None:
        """Score every candidate layout on this frame; decide after PROBE_FRAMES frames with content."""
        if self.profile is not None or frame is None or float(frame[::8, ::8].std()) <= 6.0:
            return
        reads = {}
        for name in self.detector.candidates:
            p = self.profiles[name]
            reads[name] = L.parse_frame(p, {i: self._ocr(crop_roi(frame, r.box)) for i, r in enumerate(p.rois)}, self.box)
        self.detector.add(reads)
        if self.detector.frames >= self.PROBE_FRAMES:
            best = self.detector.best()
            self.profile = self.profiles[best] if best else self.profiles["total"]
            LOG.info("OSD layout: %s %s", self.profile.name, self.detector.summary()["scores"])

    def gps(self, frame) -> dict:
        """{'text', 'lat', 'lon', 'speed'}; retries on a 2x upscale and colour variants when parsing fails."""
        if not self.enabled:
            return {"text": "", "lat": None, "lon": None, "speed": None}
        self._detect(frame)
        roi = crop_roi(frame, self._roi("gps"))
        text = self._ocr(roi)
        lat, lon, speed = parse_gps_text(text, self.box)
        tried = [text]
        for v in ("up2", "chmax", "inv"):
            if lat is not None:
                break
            t2 = self._ocr(roi, v)
            tried.append(t2)
            lat, lon, speed2 = parse_gps_text(t2, self.box)
            speed = speed if speed is not None else speed2
        if lat is None:
            lat, lon, speed2 = parse_partial(" ".join(tried), self.box)
            if lat is None or lon is None:
                lat = lon = None
            speed = speed if speed is not None else speed2
        return {"text": " | ".join(t for t in tried if t), "lat": lat, "lon": lon, "speed": speed}

    def datetime_text(self, frame) -> str:
        if not self.enabled:
            return ""
        self._detect(frame)
        roi = crop_roi(frame, self._roi("date_time"))
        text = self._ocr(roi)
        if parse_datetime(text) is None:
            for v in ("up2", "chmax"):
                t2 = self._ocr(roi, v)
                if parse_datetime(t2) is not None:
                    return t2
        return text

    def probe(self, frame) -> dict:
        g = self.gps(frame)
        dt_text = self.datetime_text(frame)
        dt = parse_datetime(dt_text)
        return {**g, "datetime": dt.isoformat() if dt else None, "dt_text": dt_text,
                "osd": looks_like_osd(g["text"], dt_text), "layout": self.layout}
