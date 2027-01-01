"""Writes core/include/spacelab/telemetry_gen.hpp from interfaces/telemetry.toml.

    python tools/make_telemetry.py            # write
    python tools/make_telemetry.py --check    # fail if the file is out of date (run by the tests)
"""
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
TYPES = {"f64": "double", "f32": "float", "u8": "std::uint8_t", "u16": "std::uint16_t", "u32": "std::uint32_t"}


def camel(name):
    return "".join(w.capitalize() for w in name.split("_"))


def header(d):
    out = ["// Generated from interfaces/telemetry.toml by tools/make_telemetry.py. Do not edit.", "#pragma once", "#include <array>",
           "#include <cstdint>", "#include <string_view>", "", "namespace spacelab::tlm {", ""]
    for name, p in d["packet"].items():
        out += [f"struct {camel(name)} {{", f"  static constexpr std::uint16_t kApid = {p['apid']};", f"  static constexpr int kPeriod = {p['period_s']};  // s"]
        out += [f"  {TYPES[f['type']]} {f['id']} = 0;" for f in p["fields"]]
        out += ["  template <class Writer>", "  void write(Writer& w) const {"] + [f"    w.{f['type']}({f['id']});" for f in p["fields"]] + ["  }", "};", ""]
    out += ["enum class EventCode : std::uint8_t {"] + [f"  k{camel(k)} = {e['code']}," for k, e in d["event"].items()] + ["};"]
    out += ["// Places in Status::findings.", "enum class Finding : std::uint8_t {"]
    out += [f"  k{camel(k)} = {e['bit']}," for k, e in d["event"].items() if "bit" in e] + ["};", ""]
    out += ["enum class Fault : std::uint8_t {"] + [f"  k{camel(k)} = {f['bit']}," for k, f in d["fault"].items()] + ["};"]
    out += [f"inline constexpr std::array<std::string_view, {len(d['fault'])}> kFaultNames = {{" + ", ".join(f'"{k}"' for k in d["fault"]) + "};", ""]
    return "\n".join(out + ["}  // namespace spacelab::tm", ""])


def main():
    d = tomllib.loads((ROOT / "interfaces/telemetry.toml").read_text(encoding="utf-8"))
    assert [f["bit"] for f in d["fault"].values()] == list(range(len(d["fault"]))), "fault bits must count up from 0"
    assert len({p["apid"] for p in d["packet"].values()}) == len(d["packet"]), "two packets share a number"
    path, text = ROOT / "core/include/spacelab/telemetry_gen.hpp", header(d)
    if "--check" in sys.argv:
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            raise SystemExit("telemetry_gen.hpp is out of date: run python tools/make_telemetry.py")
        print("telemetry_gen.hpp matches the dictionary")
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
