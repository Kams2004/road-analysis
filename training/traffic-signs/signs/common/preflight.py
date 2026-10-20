"""Preflight: host RAM / disk headroom and "no other training running" (viasafe-pothole-train).

Inside the container there is no Docker socket (on purpose), so run.sh checks the blocking containers on the host
with `docker ps --filter name=^/<name>$` and passes the result in SIGNS_BLOCKERS_CHECKED=1 /
SIGNS_BLOCKERS_RUNNING=<comma list>. Outside Docker (development) the docker CLI is queried directly.
If neither is possible the check is "unverifiable" and aborts by default (preflight.abort_if_unverifiable).
Nothing here ever stops, starts or modifies another container.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

from .notify import Notifier, kv_table

LOG = logging.getLogger("signs.preflight")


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


def docker_running(name: str, runner=subprocess.run) -> bool | None:
    """True/False if the container with this EXACT name is running, None if docker cannot be queried.
    Read-only: `docker ps` only."""
    try:
        r = runner(["docker", "ps", "-q", "--filter", f"name=^/{name}$"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return bool(r.stdout.strip())


def running_blockers(names: list[str], env=None, runner=subprocess.run) -> tuple[list[str], bool]:
    """Returns (running blocking containers, verifiable)."""
    env = os.environ if env is None else env
    if env.get("SIGNS_BLOCKERS_CHECKED") == "1":
        running = [n.strip() for n in env.get("SIGNS_BLOCKERS_RUNNING", "").split(",") if n.strip()]
        return [n for n in running if n in names] or running, True
    out, ok = [], True
    for n in names:
        st = docker_running(n, runner)
        if st is None:
            ok = False
        elif st:
            out.append(n)
    return out, ok


def preflight(cfg: dict, notifier: Notifier | None, force_concurrent: bool = False, env=None,
              runner=subprocess.run, resources=None) -> dict:
    """Abort (SystemExit(3) + e-mail) when the host lacks headroom or another training is running."""
    pf = cfg.get("preflight", {}) or {}
    r = (resources or host_resources)(Path(cfg["paths"]["work_dir"]))
    LOG.info("preflight: RAM available %.1f/%.1f GB, disk free %.1f GB, host CPUs %s, load(1m) %s",
             r["mem_available_gb"], r["mem_total_gb"], r["disk_free_gb"], r["host_cpus"], r["load1"])
    if not pf.get("enabled", True):
        return r
    problems = []
    blockers = list(pf.get("blocking_containers", []) or [])
    if blockers:
        running, verifiable = running_blockers(blockers, env, runner)
        r["blocking_running"] = ",".join(running) or "-"
        if running and not force_concurrent:
            problems.append(f"container(s) {', '.join(running)} still running - the two trainings must not "
                            "compete for the CPUs/RAM (wait for it to finish, or --force-concurrent)")
        elif running:
            LOG.warning("--force-concurrent: %s is running, continuing anyway", ", ".join(running))
        elif not verifiable and pf.get("abort_if_unverifiable", True) and not force_concurrent:
            problems.append(f"cannot verify that {', '.join(blockers)} is stopped (no docker CLI and no check "
                            "from run.sh) - start through ./run.sh, or --force-concurrent")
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
        print(msg, flush=True)
        if notifier:
            t, h = kv_table({**r, "problems": "; ".join(problems),
                             "what to do": "wait / free resources or adjust preflight.* in config.yaml, then rerun"},
                            "Preflight failed - training NOT started")
            notifier.send("preflight failed - not started", t, h)
        raise SystemExit(3)
    return r
