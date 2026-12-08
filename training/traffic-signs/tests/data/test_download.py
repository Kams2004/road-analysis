import hashlib
import http.server
import threading
import zipfile

import pytest

from signs.data import download as dl

DATA = bytes(range(256)) * 4000  # ~1 MB


class Handler(http.server.BaseHTTPRequestHandler):
    fail_first = {"n": 0}

    def log_message(self, *a):
        pass

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
        else:
            self.send_response(200)
        body = DATA[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Handler.fail_first["n"] == 0:  # first connection dies half way
            Handler.fail_first["n"] = 1
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)


@pytest.fixture
def server():
    Handler.fail_first["n"] = 0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f.zip"
    srv.shutdown()


def test_resumable_download_with_md5(server, tmp_path):
    seen = []
    out = dl.http_download(server, tmp_path / "f.bin", expected_size=len(DATA),
                           md5=hashlib.md5(DATA).hexdigest(), progress=lambda d, t: seen.append((d, t)),
                           chunk_mb=1, sleep=lambda s: None)
    assert out.read_bytes() == DATA
    assert seen[-1] == (len(DATA), len(DATA))
    assert not (tmp_path / "f.bin.part").exists()


def test_resume_from_existing_part(server, tmp_path):
    Handler.fail_first["n"] = 1
    (tmp_path / "f.bin.part").write_bytes(DATA[:1000])
    out = dl.http_download(server, tmp_path / "f.bin", expected_size=len(DATA), sleep=lambda s: None)
    assert out.read_bytes() == DATA


def test_md5_mismatch(server, tmp_path):
    Handler.fail_first["n"] = 1
    with pytest.raises(RuntimeError, match="md5 mismatch"):
        dl.http_download(server, tmp_path / "f.bin", expected_size=len(DATA), md5="0" * 32, sleep=lambda s: None)
    assert (tmp_path / "f.bin.part.bad").exists()


def test_safe_extract_blocks_zip_slip(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("ok/a.txt", "a")
        f.writestr("../evil.txt", "x")
    n = dl.safe_extract_zip(z, tmp_path / "out")
    assert n == 1 and (tmp_path / "out" / "ok" / "a.txt").exists() and not (tmp_path / "evil.txt").exists()
    assert dl.safe_extract_zip(z, tmp_path / "out") == 1  # marker -> idempotent


def test_progress_milestones_throttled_and_persisted(tmp_path, notifier):
    meta = tmp_path / "m.json"
    pm = dl.ProgressMailer(notifier, "src", meta, [25, 50, 75, 100], min_interval_s=3600)
    for d in range(0, 101, 5):
        pm(d, 100)
    subjects = [s for s, _ in notifier.sent]
    assert subjects == ["download src 25%", "download src 100%"]  # 50/75 throttled, 100 always
    pm2 = dl.ProgressMailer(notifier, "src", meta, [25, 50, 75, 100], 0)
    pm2(100, 100)
    assert len(notifier.sent) == 2  # already sent before restart


def test_kaggle_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    (tmp_path / "kaggle.json").write_text('{"username": "u", "key": "k"}')
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    assert dl.kaggle_credentials() == ("u", "k")
    monkeypatch.setenv("KAGGLE_USERNAME", "e")
    monkeypatch.setenv("KAGGLE_KEY", "f")
    assert dl.kaggle_credentials() == ("e", "f")


def test_safe_extract_tar_blocks_traversal_and_links(tmp_path):
    import io
    import tarfile

    t = tmp_path / "a.tar.bz2"
    with tarfile.open(t, "w:bz2") as tf:
        for name, data in (("ok/a.txt", b"a"), ("../evil.txt", b"x")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        link = tarfile.TarInfo("ok/link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tf.addfile(link)
    n = dl.safe_extract_tar(t, tmp_path / "out")
    assert n == 1 and (tmp_path / "out" / "ok" / "a.txt").read_bytes() == b"a"
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out" / "ok" / "link").exists()
    assert dl.safe_extract_tar(t, tmp_path / "out") == 1


def test_progress_mailer_counts_images(tmp_path, notifier):
    pm = dl.ProgressMailer(notifier, "openimages images", tmp_path / "m.json", [50, 100], 0, unit="images")
    pm(500, 1000)
    assert "500 images" in notifier.sent[0][1]
