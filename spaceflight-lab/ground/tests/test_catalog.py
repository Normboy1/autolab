import json
import os
import time

import pytest
from spacelab_ground import catalog
from spacelab_ground.__main__ import file_for

ELEMENTS = next(i for i in catalog.ITEMS if i.file == "elements.json")
NASA = next(i for i in catalog.ITEMS if i.file == "iss_nasa.oem")


def answers(url):
    return json.dumps([{"NORAD_CAT_ID": int(url.split("CATNR=")[1].split("&")[0])}]).encode()


def test_downloads_once_in_two_hours(tmp_path, verifies):
    verifies("DAT-001")
    calls = []
    one = lambda u: calls.append(u) or answers(u)  # noqa: E731
    assert catalog.get(ELEMENTS, cache=tmp_path, download=one)["copy"] == "downloaded"
    catalog.get(ELEMENTS, cache=tmp_path, download=one)
    assert len(calls) == 3  # one for each satellite, and none the second time
    old = time.time() - catalog.MIN_AGE - 1
    os.utime(tmp_path / "elements.json.tried", (old, old))
    catalog.get(ELEMENTS, cache=tmp_path, download=one)
    assert len(calls) == 6


@pytest.mark.parametrize("bad", [b"", b"<html>busy</html>", b"[]", b"{}", b"No GP data found"])
def test_a_bad_answer_never_replaces_good_data(tmp_path, bad, verifies):
    verifies("DAT-001,DAT-002")
    got = catalog.get(ELEMENTS, cache=tmp_path, download=lambda u: bad)
    assert got["path"].parent == catalog.SNAPSHOT and got["problem"] and got["copy"] == "stored"
    (tmp_path / "elements.json").write_bytes(b"good")
    os.remove(tmp_path / "elements.json.tried")
    assert catalog.get(ELEMENTS, cache=tmp_path, download=lambda u: bad)["path"].read_bytes() == b"good"


def test_no_network(tmp_path, verifies):
    verifies("DAT-002")

    def broken(url):
        raise OSError("no route")
    got = catalog.get(NASA, cache=tmp_path, download=broken)
    assert got["path"].exists() and "no route" in got["problem"]
    assert catalog.get(NASA, online=False, cache=tmp_path, download=broken)["problem"] is None


def test_every_source_says_what_it_is(verifies):
    verifies("DAT-003")
    for i in catalog.ITEMS:
        assert i.kind == "published" and i.text and (catalog.SNAPSHOT / i.file).exists()


def test_the_web_server_stays_in_its_folder(tmp_path, verifies):
    verifies("GND-004")
    (tmp_path / "web").mkdir()
    (tmp_path / "web/index.html").write_text("x")
    (tmp_path / "secret").write_text("x")
    root = tmp_path / "web"
    assert file_for("/", root) and file_for("/index.html?a=1", root)
    for bad in ("/../secret", "/%2e%2e/secret", "//etc/passwd", "/..%5csecret", "/none", "/%00", "/C:/x"):
        assert file_for(bad, root) is None, bad
