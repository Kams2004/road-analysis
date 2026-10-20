import pytest

from pothole import pipeline as pl
from pothole.common import preflight as preflight_mod


def test_preflight_aborts_and_mails(cfg, notifier, monkeypatch):
    monkeypatch.setattr(preflight_mod, "host_resources", lambda w: {"mem_total_gb": 58, "mem_available_gb": 9.5,
                                                         "swap_total_gb": 0, "disk_free_gb": 500,
                                                         "disk_total_gb": 1400, "host_cpus": 10, "load1": 5.0})
    with pytest.raises(SystemExit):
        pl.preflight(cfg, notifier)
    assert "preflight failed" in notifier.sent[-1][0] and "9.5" in notifier.sent[-1][1]


def test_preflight_passes(cfg, notifier, monkeypatch):
    monkeypatch.setattr(preflight_mod, "host_resources", lambda w: {"mem_total_gb": 58, "mem_available_gb": 20,
                                                         "swap_total_gb": 0, "disk_free_gb": 500,
                                                         "disk_total_gb": 1400, "host_cpus": 10, "load1": 5.0})
    assert pl.preflight(cfg, notifier)["mem_available_gb"] == 20 and not notifier.sent


def test_host_resources_reads_proc(tmp_path):
    r = preflight_mod.host_resources(tmp_path)
    assert r["disk_free_gb"] > 0 and r["mem_total_gb"] > 0
