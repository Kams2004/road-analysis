"""Video access with OpenCV (container side)."""
from __future__ import annotations

from pathlib import Path


def proc_size(W: int, H: int) -> tuple[int, int]:
    """Processing size. Field-only recordings (e.g. CAMTRACK 720x288 at 48 fps) are stretched back to
    the 720x576 display geometry so boxes / frames look like the other videos."""
    if H > 0 and W / H >= 2.2:
        return W, H * 2
    return W, H


class Video:
    def __init__(self, path: str | Path):
        import cv2

        self.cv2 = cv2
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise OSError(f"cannot open video {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not (1.0 <= self.fps <= 240.0):
            self.fps = 25.0
        self.frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.PW, self.PH = proc_size(self.W, self.H)
        self.duration = self.frames / self.fps if self.frames else 0.0
        self._pos = 0

    def _fix(self, frame):
        if frame is not None and (frame.shape[1], frame.shape[0]) != (self.PW, self.PH):
            frame = self.cv2.resize(frame, (self.PW, self.PH), interpolation=self.cv2.INTER_LINEAR)
        return frame

    def at(self, t: float):
        """Frame at time t (seconds) after a seek, or None."""
        idx = max(0, int(round(t * self.fps)))
        if idx != self._pos:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        self._pos = idx + 1 if ok else -1
        return self._fix(frame) if ok else None

    def sample(self, step_s: float, start: float = 0.0, end: float | None = None):
        """Yield (t, frame_index, frame) every step_s seconds by sequential decoding (no seek drift)."""
        cv2 = self.cv2
        first = int(round(start * self.fps))
        self.cap.release()                      # reopen: earlier seeks (precheck, thumbnails) moved the position
        self.cap = cv2.VideoCapture(self.path)
        if first:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        last = int(end * self.fps) if end else None
        every = max(1, int(round(step_s * self.fps)))
        i = first
        while last is None or i <= last:
            if (i - first) % every == 0:
                ok, frame = self.cap.read()
                if not ok:
                    break
                yield i / self.fps, i, self._fix(frame)
            else:
                if not self.cap.grab():
                    break
            i += 1
        self._pos = -1

    def close(self):
        self.cap.release()
