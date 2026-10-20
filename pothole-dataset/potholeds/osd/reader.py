"""OSD reading with PaddleOCR (container side). The OCR engine is the one of the API image (PaddleOCR
2.8, en PP-OCRv3 det + PP-OCRv4 rec, ~16 MB of models cached under work/cache/home/.paddleocr).
Cost: ~0.1 s per ROI on 4 CPUs, so the scanner reads the OSD only every few seconds and interpolates."""
from __future__ import annotations

import logging
import os

from .parse import CAMEROON_BOX, ROI_DATETIME, ROI_GPS, looks_like_osd, parse_datetime, parse_gps_text, parse_partial

LOG = logging.getLogger("potholeds.osd")


def crop_roi(frame, roi):
    h, w = frame.shape[:2]
    return frame[max(0, int(roi[1] * h)):min(h, int(roi[3] * h)), max(0, int(roi[0] * w)):min(w, int(roi[2] * w))]


class OsdReader:
    def __init__(self, enabled: bool = True, box: tuple | None = CAMEROON_BOX):
        self.enabled, self.box, self.engine = enabled, box, None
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

    def _ocr(self, img) -> str:
        import cv2

        if img is None or img.size == 0 or self.engine is None:
            return ""
        img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        try:
            r = self.engine.ocr(img, cls=False)
        except Exception:  # noqa: BLE001
            return ""
        if not r or not r[0]:
            return ""
        return " ".join(ln[1][0] for ln in r[0] if ln and ln[1][0].strip()).upper().strip()

    def gps(self, frame) -> dict:
        """{'text', 'lat', 'lon', 'speed'}; retries once on a 2x upscaled ROI when parsing fails."""
        import cv2

        if not self.enabled:
            return {"text": "", "lat": None, "lon": None, "speed": None}
        roi = crop_roi(frame, ROI_GPS)
        text = self._ocr(roi)
        lat, lon, speed = parse_gps_text(text, self.box)
        if lat is None:
            text2 = self._ocr(cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            lat, lon, speed2 = parse_gps_text(text2, self.box)
            if lat is None:
                lat, lon, speed2 = parse_partial(text + " " + text2, self.box)
                if lat is None or lon is None:
                    lat = lon = None
            speed = speed if speed is not None else speed2
            text = text if lat is None and not text2 else (text + " | " + text2)
        return {"text": text, "lat": lat, "lon": lon, "speed": speed}

    def datetime_text(self, frame) -> str:
        return self._ocr(crop_roi(frame, ROI_DATETIME)) if self.enabled else ""

    def probe(self, frame) -> dict:
        g = self.gps(frame)
        dt_text = self.datetime_text(frame)
        dt = parse_datetime(dt_text)
        return {**g, "datetime": dt.isoformat() if dt else None, "dt_text": dt_text,
                "osd": looks_like_osd(g["text"], dt_text)}
