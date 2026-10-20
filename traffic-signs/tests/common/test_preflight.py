import subprocess
from pathlib import Path

import pytest

from signs.common import preflight as pf

OK_RES = {"mem_total_gb": 58, "mem_available_gb": 19, "swap_total_gb": 0, "disk_free_gb": 500,
          "disk_total_gb": 1400, "host_cpus": 10, "load1": 3.0}


class FakeDocker:
    """Mocked `docker ps -q --filter name=^/<name>$` - records the calls, never runs docker."""

    def __init__(self, running=(), fail=False):
        self.running, self.fail, self.calls = set(running), fail, []

    def __call__(self, args, **kw):
        self.calls.append(args)
        if self.fail:
            raise FileNotFoundError("docker")
        name = args[-1].split("=", 1)[1].strip("^/$")
        return subprocess.CompletedProcess(args, 0, stdout="abc123\n" if name in self.running else "", stderr="")


def run(cfg, notifier, **kw):
    kw.setdefault("env", {})
    kw.setdefault("resources", lambda w: dict(OK_RES))
    return pf.preflight(cfg, notifier, **kw)


def test_refuses_while_pothole_training_runs(cfg, notifier):
    docker = FakeDocker(running={"viasafe-pothole-train"})
    with pytest.raises(SystemExit) as e:
        run(cfg, notifier, runner=docker)
    assert e.value.code == 3
    subj, text = notifier.sent[-1]
    assert "preflight failed" in subj and "viasafe-pothole-train" in text
    # only a read-only `docker ps` with the exact name filter was issued
    assert docker.calls == [["docker", "ps", "-q", "--filter", "name=^/viasafe-pothole-train$"]]


def test_refuses_from_run_sh_result(cfg, notifier):
    env = {"SIGNS_BLOCKERS_CHECKED": "1", "SIGNS_BLOCKERS_RUNNING": "viasafe-pothole-train"}
    docker = FakeDocker()
    with pytest.raises(SystemExit):
        run(cfg, notifier, env=env, runner=docker)
    assert docker.calls == []  # run.sh already checked on the host


def test_force_concurrent(cfg, notifier):
    r = run(cfg, notifier, runner=FakeDocker(running={"viasafe-pothole-train"}), force_concurrent=True)
    assert r["blocking_running"] == "viasafe-pothole-train" and not notifier.sent


def test_passes_when_pothole_stopped(cfg, notifier):
    assert run(cfg, notifier, runner=FakeDocker())["blocking_running"] == "-"
    env = {"SIGNS_BLOCKERS_CHECKED": "1", "SIGNS_BLOCKERS_RUNNING": ""}
    assert run(cfg, notifier, env=env, runner=FakeDocker(fail=True))["mem_available_gb"] == 19
    assert not notifier.sent


def test_unverifiable_aborts_by_default(cfg, notifier):
    with pytest.raises(SystemExit):
        run(cfg, notifier, runner=FakeDocker(fail=True))
    assert "cannot verify" in notifier.sent[-1][1]
    cfg["preflight"]["abort_if_unverifiable"] = False
    run(cfg, notifier, runner=FakeDocker(fail=True))


def test_name_match_is_exact(cfg, notifier):
    # a container called e.g. viasafe-pothole-train-old must not block (filter is ^/name$, mocked here)
    run(cfg, notifier, runner=FakeDocker(running={"viasafe-pothole-train-old"}))


@pytest.mark.parametrize("field,value,needle", [("mem_available_gb", 9.5, "available RAM 9.5"),
                                                ("disk_free_gb", 40, "free disk 40")])
def test_resource_limits(cfg, notifier, field, value, needle):
    res = {**OK_RES, field: value}
    with pytest.raises(SystemExit):
        run(cfg, notifier, runner=FakeDocker(), resources=lambda w: dict(res))
    assert needle in notifier.sent[-1][1]


def test_defaults_from_config(cfg):
    p = cfg["preflight"]
    assert p["min_available_ram_gb"] == 14 and p["min_free_disk_gb"] == 80
    assert p["blocking_containers"] == ["viasafe-pothole-train"]


def test_host_resources_reads_proc(tmp_path):
    r = pf.host_resources(tmp_path)
    assert r["disk_free_gb"] > 0 and r["mem_total_gb"] > 0


RUN_SH = Path(__file__).resolve().parents[2] / "run.sh"
COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"


@pytest.mark.skipif(not RUN_SH.exists(), reason="run.sh not mounted (container)")
def test_run_sh_and_compose_safety():
    sh = RUN_SH.read_text()
    for bad in ("compose down", "--remove-orphans", "system prune", "docker kill", "pkill", "killall", "systemctl",
                "docker ps -q)", "rm -f"):
        assert bad not in sh, bad
    assert 'NAME="viasafe-signs-train"' in sh and 'docker stop -t 60 "$NAME"' in sh
    assert "viasafe-signs-*)" in sh
    y = COMPOSE.read_text()
    assert "ports:" not in y and "network_mode" not in y and "docker.sock" not in y
    for k in ("cpus: ${CPUS:-6}", "mem_limit: ${MEM:-12g}", "memswap_limit: ${MEM:-12g}", "oom_score_adj: 1000",
              "pids_limit:", 'restart: "no"', "container_name: viasafe-signs-train", "name: viasafe-signs-train-net"):
        assert k in y, k
