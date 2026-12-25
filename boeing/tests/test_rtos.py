import os
import shutil

import pytest

from boeing import app
from boeing.check import SCENARIOS, fly
from boeing.rtos import conformance, demo, flight_rtos

PATH = flight_rtos.__file__


@pytest.mark.parametrize("name", ["turn", "engine_out", "bad_aoa"])
def test_flies_as_tasks(name):
    assert name in SCENARIOS and not fly(name, PATH)["problems"]


def test_healthy_meets_every_deadline_within_the_calculated_worst_case():
    f = demo.run(seconds=10)
    t = f.tasks()
    worst = flight_rtos.response_times(f.plan)
    assert t["frames"] >= 499 and t["late"] == 0 and not t["tripped"]
    assert t["worst_us"] <= worst["CONTROL"] < t["deadline_us"]
    assert 0.6 < sum(t["load"]) < 0.8


def test_runs_are_exactly_repeatable():
    assert demo.run("rtos_inversion").tasks() == demo.run("rtos_inversion").tasks()


@pytest.mark.parametrize("fault,late,tripped", [("rtos_hang", False, True), ("rtos_silent", False, True), ("rtos_inversion", True, False), ("rtos_slow", True, False)])
def test_each_failure_has_its_effect(fault, late, tripped):
    f = demo.run(fault)
    t = f.tasks()
    assert (t["late"] > 0, t["tripped"]) == (late, tripped)
    if tripped:
        assert "WATCHDOG TOOK OVER" in f.warnings and f.board.out.elevator == 0 and f.board.out.throttle > 0


def test_response_time_calculation():
    t = lambda name, period, work, lock=0: {"name": name, "period_ms": period, "work_us": work, "lock_us": lock}      # noqa: E731
    # a textbook set: periods 4, 5, 20 and work 1, 2, 5 finish within 1, 3 and 15
    assert flight_rtos.response_times([t("a", 4, 1000), t("b", 5, 2000), t("c", 20, 5000)]) == {"a": 1000, "b": 3000, "c": 15000}
    assert flight_rtos.response_times([t("a", 10, 1000, 100), t("b", 20, 5000, 3000)])["a"] == 4000
    assert flight_rtos.response_times([t("a", 10, 9000), t("b", 20, 5000)])["b"] == 50000        # finishes, long past its period
    assert flight_rtos.response_times([t("a", 10, 10000), t("b", 20, 5000)])["b"] is None         # never gets the processor


@pytest.mark.parametrize("old,new,message", [
    ("        vTaskDelayUntil(&wake, pdMS_TO_TICKS(plan[SENSORS].period_ms));", "        (void)wake;\n        return;", "task SENSORS returned"),
    ("        xSemaphoreGive(g);\n        (void)copy;", "        xSemaphoreGive(g); configASSERT(0);\n        (void)copy;", "assertion failed in task DISPLAY"),
])
def test_mistakes_in_task_code_are_explained(tmp_path, monkeypatch, old, new, message):
    shutil.copytree(os.path.join(flight_rtos.HERE, "app"), tmp_path / "rtos" / "app")
    shutil.copytree(os.path.join(flight_rtos.HERE, "..", "ofp", "src"), tmp_path / "ofp" / "src")
    f = tmp_path / "rtos" / "app" / "flight_tasks.c"
    text = f.read_text()
    assert old in text
    f.write_text(text.replace(old, new, 1))
    monkeypatch.setattr(flight_rtos, "SOURCES", [str(f) if s.endswith("flight_tasks.c") else s for s in flight_rtos.SOURCES])
    with pytest.raises(RuntimeError, match=message):
        demo.run(seconds=0.5)


def test_viewer_shows_tasks_and_takes_task_failures():
    s = app.Session(PATH)
    s.call("fault", {"name": "rtos_hang", "on": True})
    for _ in range(100):
        s.step()
    st = s.state()
    assert not s.error and "rtos_hang" in st["faults"] and st["tasks"]["tripped"] and st["tasks"]["names"][2] == "CONTROL"
    s.call("restart", {})
    s.step()
    assert not s.state()["tasks"]["tripped"] and s.state()["faults"] == []


@pytest.mark.skipif(not os.path.isdir(conformance.KERNEL), reason="run python -m boeing.rtos.conformance once to download FreeRTOS")
def test_behaves_like_the_real_freertos():
    score, _, _ = conformance.compare()
    assert len(score) == 10 and all(2 * n > total for n, total in score.values()), score
