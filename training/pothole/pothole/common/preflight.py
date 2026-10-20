"""Preflight: refuse to start (SystemExit 3 + e-mail) when the host lacks the configured RAM / disk headroom."""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from .notify import Notifier, kv_table

LOG = logging.getLogger("pothole.pipeline")


def host_resources(work: Path) -> dict:
    mem = {}
    try:
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":", 1)
            mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    work.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(work)
    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = float("nan")
    return {"mem_total_gb": round(mem.get("MemTotal", 0) / 2**30, 1),
            "mem_available_gb": round(mem.get("MemAvailable", 0) / 2**30, 1),
            "swap_total_gb": round(mem.get("SwapTotal", 0) / 2**30, 1),
            "disk_free_gb": round(du.free / 2**30, 1), "disk_total_gb": round(du.total / 2**30, 1),
            "host_cpus": os.cpu_count(), "load1": round(load1, 2)}


def preflight(cfg: dict, notifier: Notifier | None) -> dict:
    """Abort (SystemExit + e-mail) when the host does not have the configured headroom."""
    pf = cfg.get("preflight", {}) or {}
    r = host_resources(Path(cfg["paths"]["work_dir"]))
    LOG.info("preflight: RAM available %.1f/%.1f GB, disk free %.1f GB, host CPUs %s, load(1m) %s",
             r["mem_available_gb"], r["mem_total_gb"], r["disk_free_gb"], r["host_cpus"], r["load1"])
    if not pf.get("enabled", True):
        return r
    problems = []
    if r["mem_available_gb"] < float(pf.get("min_available_ram_gb", 14)):
        problems.append(f"available RAM {r['mem_available_gb']} GB < {pf.get('min_available_ram_gb', 14)} GB")
    if r["disk_free_gb"] < float(pf.get("min_free_disk_gb", 80)):
        problems.append(f"free disk {r['disk_free_gb']} GB < {pf.get('min_free_disk_gb', 80)} GB")
    mlc = pf.get("max_load_per_cpu")
    if mlc is not None and r["host_cpus"] and r["load1"] / r["host_cpus"] > float(mlc):
        problems.append(f"load {r['load1']} on {r['host_cpus']} CPUs > {mlc}/CPU")
    if problems:
        msg = "Preflight failed - nothing was started, no other process was touched:\n  " + "\n  ".join(problems)
        LOG.error(msg)
        if notifier:
            t, h = kv_table({**r, "problems": "; ".join(problems),
                             "what to do": "free resources or adjust preflight.* in config.yaml, then rerun"},
                            "Preflight failed - training NOT started")
            notifier.send("preflight failed - not started", t, h)
        raise SystemExit(3)
    return r
