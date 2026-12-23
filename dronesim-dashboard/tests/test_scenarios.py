import glob
import json
import os
import shutil
import subprocess
from xml.etree import ElementTree as ET

import pytest

from flightsim.cli import main
from flightsim.report import write_html_report, write_index
from flightsim.runner import run_suite
from flightsim.scenario import ScenarioError, apply_overrides, load_scenario, randomize, validate

from conftest import REFERENCE


def test_all_shipped_scenarios_validate():
    paths = glob.glob("scenarios/**/*.toml", recursive=True)
    assert len(paths) >= 10
    for p in paths:
        load_scenario(p)


@pytest.mark.parametrize("bad, msg", [
    ({"bogus": {}}, "unknown top-level"),
    ({"vehicle": {"mas": 1}}, "unknown vehicle parameter"),
    ({"faults": [{"type": "meteor"}]}, "unknown fault type"),
    ({"faults": [{"type": "motor_failure"}]}, "requires 'motor'"),
    ({"assert": [{"type": "reach"}]}, "requires 'target'"),
    ({"commands": [{"t": 1, "cmd": "fly_to_moon"}]}, "unknown command"),
    ({"sim": {"physics_rate": 500, "controller_rate": 300}}, "integer multiple"),
])
def test_validation_errors_are_readable(bad, msg):
    sc = {"scenario": {"name": "x"}, **bad}
    with pytest.raises(ScenarioError, match=msg):
        validate(sc)


def test_overrides():
    sc = apply_overrides(load_scenario("scenarios/hover.toml"), ["environment.wind=[3,1,0]", "vehicle.mass=1.7"])
    assert sc["environment"]["wind"] == [3, 1, 0] and sc["vehicle"]["mass"] == 1.7


def test_randomize_is_seeded_and_bounded():
    sc = load_scenario("scenarios/montecarlo/mission_dispersion.toml")
    a, da = randomize(sc, 5)
    b, db = randomize(sc, 5)
    c, dc = randomize(sc, 6)
    assert da == db and da != dc
    assert 1.5 * 0.85 <= a["vehicle"]["mass"] <= 1.5 * 1.2
    assert len(a["environment"]["wind"]) == 3 and a["environment"]["wind"][2] == 0.0


def test_reference_fsw_passes_full_suite(tmp_path):
    """Regression gate: the reference autopilot must pass every shipped scenario."""
    summary = run_suite(["scenarios"], fsw=REFERENCE, out=str(tmp_path), jobs=os.cpu_count() or 2,
                        progress=lambda *_: None)
    failed = [(r["scenario"], [a["name"] for a in r["assertions"] if not a["passed"]], r.get("harness_error"))
              for r in summary["runs"] if not r["passed"]]
    assert not failed, failed
    junit = ET.parse(tmp_path / "junit.xml").getroot()
    assert junit.tag == "testsuites" and len(junit.findall(".//testcase")) == summary["total"]
    assert (tmp_path / "index.html").exists()


def test_html_report_embeds_run(tmp_path):
    rc = main(["run", "scenarios/hover.toml", "--out", str(tmp_path), "--set", "scenario.duration=6"])
    assert rc == 1   # cut short: landed / hold assertions fail - exit code reflects it
    page = (tmp_path / "hover" / "seed_1" / "report.html").read_text()
    assert "data:font/woff2;base64," in page and "data:image/webp;base64," in page
    assert "function buildKit(" in page and 'href="report.css"' not in page
    assert "/*__RUN_DATA__*/null" not in page
    start = page.index('<script id="run-data" type="application/json">') + len('<script id="run-data" type="application/json">')
    data = json.loads(page[start:page.index("</script>", start)].replace("<\\/", "</"))
    assert data["scenario"] == "hover" and data["telemetry"]["n"] > 100
    for name in ("run.json", "telemetry.csv", "events.log", "fsw_output.log"):
        assert (tmp_path / "hover" / "seed_1" / name).exists()


def test_report_without_model_preserves_user_text(tmp_path):
    path = tmp_path / "report.html"
    run = {"scenario": "<!-- </script> /*__MODEL_DATA__*/null"}
    write_html_report(run, str(path), include_model=False)
    html = path.read_text()
    start = '<script id="run-data" type="application/json">'
    assert json.loads(html.split(start)[1].split("</script>")[0]) == run
    assert '<script id="model-data" type="application/json">null</script>' in html
    assert "data:image/webp" not in html and "function buildKit(" not in html


def test_batch_page_escapes_text_and_links(tmp_path):
    result = {"scenario": "<trial>", "seed": 4, "passed": False, "reproduce": "run <job>",
              "report": str(tmp_path / "a #1" / "report.html")}
    summary = {"runs": [result], "scenarios": {}, "passed": 0, "total": 1,
               "fsw": "<controller>", "wall_time": 1.0}
    write_index(summary, str(tmp_path / "index.html"))
    html = (tmp_path / "index.html").read_text()
    assert 'href="a%20%231/report.html"' in html and 'data-result="fail"' in html
    assert "&lt;trial&gt;" in html and "&lt;job&gt;" in html and "&lt;controller&gt;" in html


def test_cli_exit_codes(tmp_path, capsys):
    assert main(["validate", "scenarios"]) == 0
    assert main(["run", "does/not/exist.toml", "--out", str(tmp_path)]) == 2
    assert main(["info"]) == 0
    assert "motor_failure" in capsys.readouterr().out


@pytest.mark.skipif(not shutil.which("cc"), reason="no C compiler")
def test_c_flight_software(tmp_path):
    subprocess.run(["make", "-s", "-C", "examples/c_fsw"], check=True)
    rc = main(["run", "examples/c_fsw/c_hover.toml", "--out", str(tmp_path), "--no-report"])
    assert rc == 0
