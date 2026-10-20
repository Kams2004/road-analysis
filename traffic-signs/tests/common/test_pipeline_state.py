import json

import pytest

from signs import pipeline as pl
from signs.common.state import STAGES, Lock, State


def fns(log, fail_once=None):
    state = {"failed": set()}

    def mk(name):
        def f(cfg, n):
            log.append(name)
            if name == fail_once and name not in state["failed"]:
                state["failed"].add(name)
                raise RuntimeError("boom")
            return {"stage": name}
        return f

    return {s: mk(s) for s in STAGES}


def test_stage_order():
    # the detector is trained before the crops: not_a_sign needs the detector's false positives
    assert STAGES.index("train_detector") < STAGES.index("build_crops") < STAGES.index("train_classifier")
    assert STAGES[-2:] == ["evaluate_calibrate", "package"]


def test_run_all_then_skip(cfg, notifier):
    log = []
    p = pl.Pipeline(cfg, notifier, fns(log))
    p.run_all()
    assert log == STAGES
    pl.Pipeline(cfg, notifier, fns(log)).run_all()
    assert log == STAGES  # nothing re-run


def test_failure_then_resume(cfg, notifier):
    log = []
    f = fns(log, fail_once="build_crops")
    with pytest.raises(RuntimeError):
        pl.Pipeline(cfg, notifier, f).run_all()
    st = json.loads(open(pl.path(cfg, "state_file")).read())["stages"]
    assert st["build_crops"]["status"] == "failed" and "boom" in st["build_crops"]["error"]
    assert st["train_detector"]["status"] == "done"
    assert any("FAILED" in s for s, _ in notifier.sent)
    log.clear()
    pl.Pipeline(cfg, notifier, f).run_all()
    assert log == STAGES[STAGES.index("build_crops"):]
    assert any("(resume)" in s for s, _ in notifier.sent)


def test_crash_while_running_is_resumed(cfg, notifier):
    st = State(pl.path(cfg, "state_file"))
    for s in STAGES[:2]:
        st.set(s, status="done")
    st.set("train_detector", status="running", attempts=1)  # simulated reboot mid-training
    log = []
    pl.Pipeline(cfg, notifier, fns(log)).run_all()
    assert log == STAGES[2:]
    assert State(pl.path(cfg, "state_file")).get("train_detector")["attempts"] == 2


def test_reset_from_and_purge(cfg, notifier):
    pl.Pipeline(cfg, notifier, fns([])).run_all()
    crops = pl.path(cfg, "crops_dir")
    crops.mkdir(parents=True)
    (crops / "x").write_text("1")
    rc = pl.main(["reset", "build_crops", "--purge", "--set", f"paths.work_dir={cfg['paths']['work_dir']}"])
    assert rc == 0 and not crops.exists()
    st = State(pl.path(cfg, "state_file"))
    assert st.get("train_detector")["status"] == "done"
    assert all(st.get(s)["status"] == "pending" for s in STAGES[STAGES.index("build_crops"):])


def test_lock_prevents_concurrent_runs(tmp_path):
    with Lock(tmp_path / "x.lock"):
        with pytest.raises(SystemExit):
            with Lock(tmp_path / "x.lock"):
                pass


def test_keyboard_interrupt_marks_interrupted(cfg, notifier):
    def stop(cfg, n):
        raise KeyboardInterrupt

    f = fns([])
    f["download"] = stop
    with pytest.raises(KeyboardInterrupt):
        pl.Pipeline(cfg, notifier, f).run_all()
    assert State(pl.path(cfg, "state_file")).get("download")["status"] == "interrupted"
    assert not any("FAILED" in s for s, _ in notifier.sent)
