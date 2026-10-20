import json

import pytest

from pothole.common import notify

ENV = {"EMAIL_USER": "sender@example.com", "GRAPH_CLIENT_ID": "cid", "GRAPH_TENANT_ID": "tid",
       "GRAPH_CLIENT_SECRET": "SUPERSECRET-VALUE", "NOTIFY_TO": "a@example.com, b@example.com"}


class Resp:
    def __init__(self, code, body=None):
        self.status_code = code
        self._b = body or {}

    def json(self):
        return self._b


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(notify.time, "sleep", lambda s: None)


def make(env=ENV, tmp_path=None, **cfg):
    c = {"notify": {"retries": 3, "backoff_s": 0, **cfg}}
    return notify.Notifier(c, log_path=(tmp_path / "n.log") if tmp_path else None, env=dict(env))


def test_graph_success(monkeypatch, tmp_path):
    calls = []

    def post(url, data=None, headers=None, timeout=None):
        calls.append((url, data, headers))
        if "oauth2" in url:
            assert data["scope"] == "https://graph.microsoft.com/.default"
            assert data["grant_type"] == "client_credentials"
            return Resp(200, {"access_token": "tok", "expires_in": 3600})
        return Resp(202)

    monkeypatch.setattr(notify.requests, "post", post)
    n = make(tmp_path=tmp_path)
    assert n.send("hello", "body text") is True
    assert n.send("again", "body") is True
    assert sum("oauth2" in c[0] for c in calls) == 1  # token cached
    url, data, headers = calls[1]
    assert url == "https://graph.microsoft.com/v1.0/users/sender@example.com/sendMail"
    msg = json.loads(data)["message"]
    assert msg["subject"] == "[VIASafe pothole] hello"
    assert msg["body"]["contentType"] == "HTML" and "body text" in msg["body"]["content"]
    assert [r["emailAddress"]["address"] for r in msg["toRecipients"]] == ["a@example.com", "b@example.com"]
    log = (tmp_path / "n.log").read_text()
    assert "sent" in log and "SUPERSECRET" not in log


def test_403_never_raises_and_explains(monkeypatch, tmp_path, caplog):
    n_send = []

    def post(url, data=None, headers=None, timeout=None):
        if "oauth2" in url:
            return Resp(200, {"access_token": "tok", "expires_in": 3600})
        n_send.append(1)
        return Resp(403, {"error": {"code": "ErrorAccessDenied", "message": "Access is denied."}})

    monkeypatch.setattr(notify.requests, "post", post)
    n = make(tmp_path=tmp_path)
    assert n.send("x", "y") is False
    assert len(n_send) == 1  # permanent error: no pointless retries
    assert "Mail.Send" in caplog.text
    assert "failed" in (tmp_path / "n.log").read_text()


def test_notify_test_403_message(monkeypatch, capsys):
    monkeypatch.setattr(notify.requests, "post", lambda url, **k: Resp(200, {"access_token": "t"})
                        if "oauth2" in url else Resp(403, {"error": {"code": "ErrorAccessDenied"}}))
    assert make().test() == 2
    out = capsys.readouterr().out
    assert "Mail.Send" in out and "SUPERSECRET" not in out


def test_transient_errors_are_retried(monkeypatch):
    state = {"n": 0}

    def post(url, data=None, headers=None, timeout=None):
        if "oauth2" in url:
            return Resp(200, {"access_token": "tok"})
        state["n"] += 1
        if state["n"] < 3:
            return Resp(503)
        return Resp(202)

    monkeypatch.setattr(notify.requests, "post", post)
    assert make().send("x", "y") is True and state["n"] == 3


def test_network_exception_never_raises(monkeypatch):
    def boom(*a, **k):
        raise notify.requests.ConnectionError("down")

    monkeypatch.setattr(notify.requests, "post", boom)
    assert make().send("x", "y") is False


def test_not_configured_and_disabled(monkeypatch):
    monkeypatch.setattr(notify.requests, "post", lambda *a, **k: pytest.fail("no HTTP expected"))
    assert make(env={}).send("x", "y") is False
    assert make(enabled=False).send("x", "y") is False


def test_smtp_fallback_from_graph_order(monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            self.host = host

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            pass

        def login(self, u, p):
            assert p == "pw"

        def sendmail(self, frm, to, msg):
            sent.append((frm, to, msg))

    monkeypatch.setattr(notify.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(notify.requests, "post", lambda *a, **k: pytest.fail("SMTP is primary, Graph not used"))
    env = {**ENV, "SMTP_USER": "u@gmail.com", "SMTP_PASSWORD": "p w"}  # spaces stripped like Gmail app pw
    assert make(env=env).send("subj", "text") is True
    frm, to, msg = sent[0]
    assert frm == "u@gmail.com" and to == ["a@example.com", "b@example.com"] and "multipart/alternative" in msg


def test_load_env_file(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("# c\nexport FOO_X='bar'\nEMPTY_Y=\n")
    monkeypatch.delenv("FOO_X", raising=False)
    notify.load_env_file(p)
    import os
    assert os.environ["FOO_X"] == "bar"


class GmailSMTP:
    instances = []
    fail_login = None

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.tls, self.sent = host, port, False, []
        GmailSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        self.tls = True

    def login(self, u, p):
        if GmailSMTP.fail_login:
            raise notify.smtplib.SMTPAuthenticationError(535, b"5.7.8 Username and Password not accepted")

    def sendmail(self, frm, to, msg):
        self.sent.append((frm, to, msg))


@pytest.fixture
def gmail(monkeypatch):
    GmailSMTP.instances, GmailSMTP.fail_login = [], None
    monkeypatch.setattr(notify.smtplib, "SMTP", GmailSMTP)
    monkeypatch.setattr(notify.requests, "post", lambda *a, **k: pytest.fail("no Graph expected"))
    return GmailSMTP


def test_gmail_defaults(gmail):
    n = make(env={"SMTP_USER": "me@gmail.com", "SMTP_PASSWORD": "abcd efgh ijkl mnop"})
    assert n.send("hi", "body") is True
    s = gmail.instances[0]
    assert (s.host, s.port, s.tls) == ("smtp.gmail.com", 587, True)
    frm, to, msg = s.sent[0]
    assert frm == "me@gmail.com" and to == ["me@gmail.com"]  # NOTIFY_TO defaults to SMTP_USER
    assert "[VIASafe pothole] hi" in msg


def test_gmail_535_explained_no_retry(gmail, capsys, tmp_path):
    gmail.fail_login = True
    n = make(env={"SMTP_USER": "me@gmail.com", "SMTP_PASSWORD": "wrong", "NOTIFY_TO": "x@y.z"}, tmp_path=tmp_path)
    assert n.send("x", "y") is False
    assert len(gmail.instances) == 1  # permanent: not retried
    assert n.test() == 2
    out = capsys.readouterr().out
    assert "535" in out and "App password" in out and "wrong" not in out
    assert "wrong" not in (tmp_path / "n.log").read_text()
