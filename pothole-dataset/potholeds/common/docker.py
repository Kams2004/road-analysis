"""Re-run a kit command inside the API image (ultralytics + torch + cv2 + PaddleOCR).

Every input path is bind-mounted at its *own* absolute path (videos and models read-only, the work dir
read-write), so paths in metadata are host paths and nothing needs translating. One job at a time:
the container has a fixed name, so a second heavy job is refused by Docker itself.
"""
from __future__ import annotations

import os
import shutil
import subprocess

from pathlib import Path

from .paths import KIT_DIR, models_dir

IMAGE = os.environ.get("POTHOLEDS_IMAGE", "road-analysis-api_api:latest")
NAME = "potholeds-job"


def _mount(src: Path, ro: bool) -> list[str]:
    s = str(Path(src).resolve())
    return ["--mount", f"type=bind,source={s},target={s}" + (",readonly" if ro else "")]


def run(argv: list[str], *, work: Path, inputs: list[Path], cpus: str | None = None, mem: str | None = None) -> int:
    if not shutil.which("docker"):
        raise SystemExit("docker not found - run inside the API image or install ultralytics locally")
    cpus = cpus or os.environ.get("POTHOLEDS_CPUS", "4")
    mem = mem or os.environ.get("POTHOLEDS_MEM", "4g")
    ps = subprocess.run(["docker", "ps", "-q", "--filter", f"name=^/{NAME}$"], capture_output=True, text=True)
    if ps.stdout.strip():
        raise SystemExit(f"a kit job ({NAME}) is already running - one heavy job at a time (docker logs -f {NAME})")
    home = work / "cache" / "home"
    for d in (home, work / "cache" / "yolo"):
        d.mkdir(parents=True, exist_ok=True)
    cmd = ["docker", "run", "--rm", "--name", NAME, "--cpus", cpus, "-m", mem, "--memory-swap", mem,
           "--user", f"{os.getuid()}:{os.getgid()}", "--init",
           "-e", "POTHOLEDS_IN_DOCKER=1", "-e", f"POTHOLEDS_WORK={work}", "-e", f"POTHOLEDS_MODELS={models_dir()}",
           "-e", f"HOME={home}", "-e", f"YOLO_CONFIG_DIR={work / 'cache' / 'yolo'}",
           "-e", f"MPLCONFIGDIR={work / 'cache' / 'mpl'}", "-e", f"OMP_NUM_THREADS={int(float(cpus))}",
           "-e", f"MKL_NUM_THREADS={int(float(cpus))}", "-e", f"PYTHONPATH={KIT_DIR}", "-e", "PYTHONUNBUFFERED=1",
           "-e", "PYTHONDONTWRITEBYTECODE=1",
           # torch + paddle share the CPU quota: no OpenMP spin-waiting between the two engines
           "-e", "OMP_WAIT_POLICY=PASSIVE", "-e", "KMP_BLOCKTIME=0", "-w", str(KIT_DIR)]
    cmd += _mount(KIT_DIR, True) + _mount(work, False)
    seen = {KIT_DIR.resolve(), work.resolve()}
    md = models_dir().resolve()
    if md.exists():
        cmd += _mount(md, True)
        seen.add(md)
    for p in inputs:
        p = Path(p).resolve()
        if p in seen or any(str(p).startswith(str(s) + "/") for s in seen):
            continue
        seen.add(p)
        cmd += _mount(p, True)
    cmd += [IMAGE, "python", "-m", "potholeds", *argv]
    print(f"[docker] {IMAGE} --cpus {cpus} -m {mem}: potholeds {' '.join(argv[:3])} ...", flush=True)
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        subprocess.call(["docker", "stop", "-t", "5", NAME], stdout=subprocess.DEVNULL)
        return 130


def have_ml() -> bool:
    try:
        import cv2  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def need_docker() -> bool:
    return os.environ.get("POTHOLEDS_IN_DOCKER") != "1" and os.environ.get("POTHOLEDS_LOCAL") != "1"



