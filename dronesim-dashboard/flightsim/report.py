"""Run reports: self-contained HTML dashboard, JUnit XML and batch index."""

from __future__ import annotations

import base64
import html
import json
import os
from functools import cache
from importlib import resources
from string import Template
from urllib.parse import quote
from xml.etree import ElementTree as ET

PLACEHOLDER = "/*__RUN_DATA__*/null"
MODEL_PLACEHOLDER = "/*__MODEL_DATA__*/null"
_MODEL_CACHE: list = []


def visual_model() -> str | None:
    """Compact JSON of the X500 visual mesh for the 3D replay (None if the asset is missing)."""
    if not _MODEL_CACHE:
        res = resources.files("flightsim").joinpath("assets/x500/x500_visual.json")
        try:
            _MODEL_CACHE.append(json.dumps(json.loads(res.read_text(encoding="utf-8")), separators=(",", ":")))
        except (FileNotFoundError, OSError):
            _MODEL_CACHE.append(None)
    return _MODEL_CACHE[0]


def _resource(path: str):
    return resources.files("flightsim").joinpath(path)


@cache
def _data_url(path: str, mime: str) -> str:
    data = base64.b64encode(_resource(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


@cache
def _report_style() -> str:
    font = "world/viewer/vendor/rajdhani/rajdhani-latin-700-normal.woff2"
    css = _resource("dashboard/report.css").read_text(encoding="utf-8")
    css = css.replace("../" + font, _data_url(font, "font/woff2"))
    license_text = _resource("world/viewer/vendor/rajdhani/LICENSE").read_text(encoding="utf-8")
    return f"<style>/*{license_text}*/\n{css}</style>"


def dashboard_template() -> str:
    template = _resource("dashboard/dashboard.html").read_text(encoding="utf-8")
    return template.replace('<link rel="stylesheet" href="report.css">', _report_style())


def write_html_report(result: dict, path: str, include_model: bool = True):
    # Escape '<' as JSON so even HTML comment openers survive a round trip.
    data = json.dumps(result, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = dashboard_template()
    model = visual_model() if include_model else None
    if model:
        kit = _resource("world/viewer/kit.js").read_text(encoding="utf-8")
        page = page.replace("/*__BODYWORK__*/", kit, 1)
        sky = _data_url("world/viewer/alpine-dusk.webp", "image/webp")
        license_text = _resource("assets/x500/LICENSE-PX4-models").read_text(encoding="utf-8")
        page = page.replace("<!-- MODEL_ASSETS -->",
                            f'<img hidden id="sky" alt="" src="{sky}"><!--{license_text}-->')
    page = page.replace(MODEL_PLACEHOLDER, (model or "null").replace("<", r"\u003c"), 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page.replace(PLACEHOLDER, data, 1))


def write_junit(results: list[dict], path: str, suite_name="flightsim"):
    """One <testcase> per run; failures carry each failed assertion and FSW errors."""
    suites = ET.Element("testsuites")
    by_scenario: dict[str, list] = {}
    for r in results:
        by_scenario.setdefault(r["scenario"], []).append(r)
    for scen, runs in by_scenario.items():
        ts = ET.SubElement(suites, "testsuite", name=f"{suite_name}.{scen}", tests=str(len(runs)),
                           failures=str(sum(1 for r in runs if not r["passed"] and not r.get("harness_error"))),
                           errors=str(sum(1 for r in runs if r.get("harness_error"))),
                           time=f"{sum(r.get('stats', {}).get('wall_time', 0) or 0 for r in runs):.3f}")
        for r in runs:
            tc = ET.SubElement(ts, "testcase", classname=f"{suite_name}.{scen}", name=f"seed_{r['seed']}",
                               time=f"{r.get('stats', {}).get('wall_time', 0) or 0:.3f}")
            if r.get("harness_error"):
                e = ET.SubElement(tc, "error", message=r["harness_error"][:500])
                e.text = r["harness_error"]
                continue
            failed = [a for a in r["assertions"] if not a["passed"]]
            if failed or not r["passed"]:
                msg = "; ".join(f"{a['name']}: {a['message']}" for a in failed) or "failed"
                f = ET.SubElement(tc, "failure", message=msg[:500], type="AssertionFailure")
                lines = [f"[t={a['t_fail']:.3f}s] {a['name']}: {a['message']}" if a["t_fail"] is not None
                         else f"{a['name']}: {a['message']}" for a in failed]
                if r.get("error"):
                    lines.append(f"FSW {r['error']['kind']}: {r['error']['message']}")
                if r.get("report"):
                    lines.append(f"report: {r['report']}")
                lines.append(f"reproduce: {r.get('reproduce', '')}")
                f.text = "\n".join(lines)
            out = ET.SubElement(tc, "system-out")
            out.text = "\n".join(f"[{e['t']:.3f}] {e['kind']}: {e['name']} {e['detail']}".rstrip()
                                 for e in r.get("events", [])[:400])
    ET.indent(suites)
    ET.ElementTree(suites).write(path, encoding="utf-8", xml_declaration=True)


def write_index(summary: dict, path: str):
    """Batch / Monte Carlo summary page linking every run report."""
    esc = html.escape
    rows = []
    for r in summary["runs"]:
        status = "pass" if r["passed"] else ("error" if r.get("harness_error") else "fail")
        failed = "; ".join(a["name"] + (f" @ {a['t_fail']:.2f}s" if a.get("t_fail") is not None else "")
                           for a in r.get("assertions", []) if not a["passed"])
        if r.get("harness_error"):
            failed = r["harness_error"].splitlines()[0]
        command = ""
        if r.get("reproduce"):
            command = f'<details><summary>Reproduce</summary><code>{esc(r["reproduce"])}</code></details>'
        link = ""
        if r.get("report"):
            rel = os.path.relpath(r["report"], os.path.dirname(path)).replace(os.sep, "/")
            link = f'<a class="action" href="{esc(quote(rel))}">Replay</a>'
        rows.append(f'<tr data-result="{status}"><td>{esc(r["scenario"])}</td><td>{esc(str(r["seed"]))}</td>'
                    f'<td><span class="badge {status}">{status}</span></td>'
                    f'<td>{esc(failed)}{command}</td><td>{link}</td></tr>')
    scenarios = []
    for name, s in summary["scenarios"].items():
        counts = sorted(s["failure_counts"].items(), key=lambda kv: -kv[1])
        checks = ", ".join(f"{esc(k)} ×{v}" for k, v in counts)
        percent = f'{s["pass_rate"] * 100:.1f}%'
        scenarios.append(
            f'<button data-name="{esc(name)}" aria-pressed="false"><span>{esc(name)}</span>'
            f'<span class="sub">{s["passed"]}/{s["runs"]} · {percent}</span>'
            f'<span class="progress"><i style="width:{percent}"></i></span>'
            + (f'<small>{checks}</small>' if checks else "") + '</button>'
        )
    total, passed = summary["total"], summary["passed"]
    errors = summary.get("errors", 0)
    failed = total - passed - errors
    template = Template(_resource("dashboard/index.html").read_text(encoding="utf-8"))
    page = template.substitute(
        style=_report_style(), sky=_data_url("world/viewer/alpine-dusk.webp", "image/webp"),
        fsw=esc(summary["fsw"]), total=total, passed=passed, failed=failed, errors=errors,
        fail_class="fail" if failed else "", error_class="error" if errors else "",
        seconds=f'{summary["wall_time"]:.1f}', percent=f"{100 * passed / total if total else 0:.1f}%",
        count=len(scenarios), scenarios="".join(scenarios), runs="".join(rows),
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
