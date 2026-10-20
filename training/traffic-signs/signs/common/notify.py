"""E-mail notifications: Gmail SMTP (primary, default), Microsoft Graph only as an optional fallback.

Environment (from traffic-signs/.env, never logged):
  SMTP_HOST (default smtp.gmail.com), SMTP_PORT (default 587, STARTTLS), SMTP_USER, SMTP_PASSWORD (Gmail app
  password). From = SMTP_USER.   NOTIFY_TO = recipient(s), comma separated (default SMTP_USER).
  Optional fallback, used only if all present: EMAIL_USER, GRAPH_CLIENT_ID, GRAPH_TENANT_ID, GRAPH_CLIENT_SECRET.

A notification never raises: failures are logged, retried with backoff and written to notifications.log.
"""
from __future__ import annotations

import html
import json
import logging
import os
import smtplib
import socket
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import requests

LOG = logging.getLogger("signs.notify")

TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
SEND_URL = "https://graph.microsoft.com/v1.0/users/{user}/sendMail"
SCOPE = "https://graph.microsoft.com/.default"

EXPLAIN_403 = (
    "Microsoft Graph returned 403 Forbidden for sendMail.\n"
    "The app registration (GRAPH_CLIENT_ID) most likely lacks the *Application* permission 'Mail.Send'\n"
    "(Microsoft Graph > Application permissions > Mail.Send) with *admin consent granted* in the tenant,\n"
    "or an Exchange ApplicationAccessPolicy restricts which mailboxes it may send as (EMAIL_USER must be allowed).\n"
    "Fix in Entra ID: App registrations > <app> > API permissions > Add Mail.Send (Application) > Grant admin consent.\n"
    "(Graph is only the optional fallback - the primary transport is SMTP_USER/SMTP_PASSWORD.)"
)
EXPLAIN_535 = (
    "SMTP authentication failed (535 bad credentials).\n"
    "For Gmail, SMTP_PASSWORD must be a 16-character *App password* (Google account > Security > 2-Step "
    "Verification > App passwords), not the normal account password; 2-Step Verification must be enabled, and "
    "SMTP_USER must be the full Gmail address the app password belongs to. Spaces in the app password are ignored."
)
EXPLAIN_401 = ("Graph authentication failed (401/400 on token): check GRAPH_TENANT_ID, GRAPH_CLIENT_ID and "
               "GRAPH_CLIENT_SECRET (secret may be expired).")


class NotifyError(Exception):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def load_env_file(p: str | Path) -> None:
    """Minimal .env loader (KEY=VALUE, # comments, optional quotes). Existing env vars win."""
    p = Path(p)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        k, _, v = line.partition("=")
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k.strip(), v)


class Notifier:
    def __init__(self, cfg: dict | None = None, log_path: str | Path | None = None,
                 dry_run: bool = False, env: dict | None = None):
        ncfg = (cfg or {}).get("notify", {})
        self.enabled = bool(ncfg.get("enabled", True)) and not dry_run
        self.prefix = ncfg.get("subject_prefix", "[VIASafe signs]")
        self.retries = int(ncfg.get("retries", 4))
        self.backoff = float(ncfg.get("backoff_s", 5))
        self.env = env if env is not None else os.environ
        self.log_path = Path(log_path) if log_path else None
        self._token: str | None = None
        self._token_exp = 0.0
        self.host = socket.gethostname()

    # ------------------------------------------------------------------ config
    def _e(self, k: str, default: str = "") -> str:
        return (self.env.get(k) or default).strip()

    @property
    def graph_configured(self) -> bool:
        return all(self._e(k) for k in ("EMAIL_USER", "GRAPH_CLIENT_ID", "GRAPH_TENANT_ID", "GRAPH_CLIENT_SECRET"))

    @property
    def smtp_configured(self) -> bool:
        return bool(self._e("SMTP_USER") and self._e("SMTP_PASSWORD"))

    @property
    def recipients(self) -> list[str]:
        to = self._e("NOTIFY_TO") or self._e("SMTP_USER") or self._e("EMAIL_USER")
        return [a.strip() for a in to.split(",") if a.strip()]

    # ------------------------------------------------------------------ transport
    def _get_token(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        r = requests.post(
            TOKEN_URL.format(tenant=self._e("GRAPH_TENANT_ID")),
            data={
                "client_id": self._e("GRAPH_CLIENT_ID"),
                "client_secret": self._e("GRAPH_CLIENT_SECRET"),
                "scope": SCOPE,
                "grant_type": "client_credentials",
            },
            timeout=30,
        )
        if r.status_code != 200:
            raise NotifyError(f"token request failed: HTTP {r.status_code} {_err_code(r)}", r.status_code)
        j = r.json()
        self._token = j["access_token"]
        self._token_exp = time.time() + float(j.get("expires_in", 3600))
        return self._token

    def _send_graph(self, subject: str, text: str, html_body: str) -> None:
        token = self._get_token()
        msg = {
            "message": {
                "subject": subject,
                "body": {"contentType": "HTML", "content": html_body},
                "toRecipients": [{"emailAddress": {"address": a}} for a in self.recipients],
            },
            "saveToSentItems": False,
        }
        r = requests.post(
            SEND_URL.format(user=self._e("EMAIL_USER")),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            data=json.dumps(msg),
            timeout=30,
        )
        if r.status_code == 401:
            self._token = None
        if r.status_code not in (200, 202):
            raise NotifyError(f"sendMail failed: HTTP {r.status_code} {_err_code(r)}", r.status_code)

    def _send_smtp(self, subject: str, text: str, html_body: str) -> None:
        host = self._e("SMTP_HOST", "smtp.gmail.com")
        port = int(self._e("SMTP_PORT", "587"))
        user = self._e("SMTP_USER")
        password = self._e("SMTP_PASSWORD").replace(" ", "")  # Gmail shows app passwords in groups of 4
        m = MIMEMultipart("alternative")
        m["Subject"], m["From"], m["To"] = subject, user, ", ".join(self.recipients)
        m.attach(MIMEText(text, "plain", "utf-8"))
        m.attach(MIMEText(html_body, "html", "utf-8"))
        try:
            srv = smtplib.SMTP_SSL(host, port, timeout=30) if port == 465 else smtplib.SMTP(host, port, timeout=30)
            with srv:
                if port != 465 and self._e("SMTP_STARTTLS", "true").lower() not in ("0", "false", "no"):
                    srv.starttls()
                srv.login(user, password)
                srv.sendmail(user, self.recipients, m.as_string())
        except smtplib.SMTPAuthenticationError as e:
            raise NotifyError(f"SMTP authentication failed: {e.smtp_code} {_smtp_msg(e)}", 535) from None
        except smtplib.SMTPRecipientsRefused as e:
            raise NotifyError(f"SMTP recipients refused: {list(e.recipients)}", 550) from None
        except smtplib.SMTPResponseException as e:
            code = int(e.smtp_code)
            # 5xx = permanent, 4xx = transient
            raise NotifyError(f"SMTP error {code} {_smtp_msg(e)}", code if code >= 500 else None) from None

    # ------------------------------------------------------------------ public
    def send(self, subject: str, text: str, html_body: str | None = None, *, raise_errors: bool = False) -> bool:
        """Send a mail. Returns True on success. Never raises unless raise_errors=True."""
        full_subject = f"{self.prefix} {subject}".strip()
        html_body = html_body or text_to_html(text)
        footer = f"\n\n-- host {self.host}, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}"
        text = text + footer
        html_body = html_body + f"<hr><small>host {html.escape(self.host)}, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}</small>"
        if not self.enabled:
            LOG.info("[mail disabled] %s", full_subject)
            self._log(full_subject, "skipped", "disabled/dry-run")
            return False
        if not self.recipients or not (self.graph_configured or self.smtp_configured):
            LOG.warning("[mail not configured] %s", full_subject)
            self._log(full_subject, "skipped", "no SMTP_USER/SMTP_PASSWORD (or Graph) credentials or recipient")
            return False
        transports = []
        if self.smtp_configured:
            transports.append(("smtp", self._send_smtp))
        if self.graph_configured:
            transports.append(("graph", self._send_graph))
        last_err: Exception | None = None
        for name, fn in transports:
            for attempt in range(1, self.retries + 1):
                try:
                    fn(full_subject, text, html_body)
                    LOG.info("[mail sent via %s] %s", name, full_subject)
                    self._log(full_subject, "sent", name)
                    return True
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    status = getattr(e, "status", None)
                    LOG.warning("[mail %s attempt %d/%d failed] %s", name, attempt, self.retries, e)
                    if status is not None and (status in (400, 401, 403, 404) or status >= 500 and name == "smtp"):
                        # permanent -> next transport
                        if status == 403 and name == "graph":
                            LOG.warning(EXPLAIN_403)
                        if status == 535:
                            LOG.warning(EXPLAIN_535)
                        break
                    if attempt < self.retries:
                        time.sleep(self.backoff * (2 ** (attempt - 1)))
        self._log(full_subject, "failed", str(last_err))
        if raise_errors and last_err:
            raise last_err
        return False

    def _log(self, subject: str, status: str, detail: str) -> None:
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status,
                                    "subject": subject, "detail": detail[:500]}) + "\n")
        except OSError:
            pass

    def test(self) -> int:
        """notify-test: send a test mail and explain errors. Returns a process exit code."""
        print(f"SMTP configured: {self.smtp_configured} (host {self._e('SMTP_HOST', 'smtp.gmail.com')}:"
              f"{self._e('SMTP_PORT', '587')}) | Graph fallback configured: {self.graph_configured} | "
              f"recipients: {len(self.recipients)}")
        if not self.enabled:
            print("Notifications disabled in config (notify.enabled=false).")
            return 1
        try:
            ok = self.send("test notification",
                           "This is a test e-mail from the VIASafe traffic-sign training pipeline.\n"
                           "If you read this, notifications work.", raise_errors=True)
        except NotifyError as e:
            print(f"FAILED: {e}")
            if e.status == 535:
                print(EXPLAIN_535)
            elif e.status == 403:
                print(EXPLAIN_403)
            elif e.status in (400, 401):
                print(EXPLAIN_401)
            return 2
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {e}")
            return 2
        print("OK - test mail sent." if ok else "Not sent (see log).")
        return 0 if ok else 2


def _err_code(r: requests.Response) -> str:
    """Graph/AAD error code only (no tokens, no secrets)."""
    try:
        j = r.json()
        if "error" in j and isinstance(j["error"], dict):
            return f"{j['error'].get('code', '')}: {str(j['error'].get('message', ''))[:200]}"
        return f"{j.get('error', '')}: {str(j.get('error_description', ''))[:200]}"
    except Exception:  # noqa: BLE001
        return ""


def _smtp_msg(e: smtplib.SMTPResponseException) -> str:
    msg = e.smtp_error.decode(errors="replace") if isinstance(e.smtp_error, bytes) else str(e.smtp_error)
    return " ".join(msg.split())[:200]


def text_to_html(text: str) -> str:
    return ("<div style='font-family:Segoe UI,Arial,sans-serif;font-size:14px'>"
            f"<pre style='font-family:Consolas,monospace;font-size:13px;white-space:pre-wrap'>{html.escape(text)}</pre>"
            "</div>")


def kv_table(rows: dict, title: str = "") -> tuple[str, str]:
    """Build (text, html) for a key/value summary."""
    text = (title + "\n" if title else "") + "\n".join(f"  {k}: {v}" for k, v in rows.items())
    trs = "".join(f"<tr><td style='padding:2px 10px 2px 0;color:#555'>{html.escape(str(k))}</td>"
                  f"<td style='padding:2px 0'><b>{html.escape(str(v))}</b></td></tr>" for k, v in rows.items())
    h = (f"<div style='font-family:Segoe UI,Arial,sans-serif;font-size:14px'>"
         f"{'<h3>' + html.escape(title) + '</h3>' if title else ''}<table>{trs}</table></div>")
    return text, h


def make_notifier(cfg: dict, dry_run: bool = False) -> Notifier:
    from .core import path

    return Notifier(cfg, log_path=path(cfg, "log_dir") / "notifications.log", dry_run=dry_run)
