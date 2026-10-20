import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from signs.common import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("SIGNS_WORK_DIR", raising=False)
    c = load_config()
    c["paths"]["work_dir"] = str(tmp_path / "work")
    c["resources"]["io_workers"] = 1
    c["notify"]["backoff_s"] = 0
    return c


class FakeNotifier:
    def __init__(self):
        self.sent = []

    def send(self, subject, text, html_body=None, **kw):
        self.sent.append((subject, text))
        return True


@pytest.fixture
def notifier():
    return FakeNotifier()
