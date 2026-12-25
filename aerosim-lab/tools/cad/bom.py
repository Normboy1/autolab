"""Parts list and cost, counted from the CAD. Every Part says how it is made (Part.make):

    ("print", label)            3D print: grams from the part's mass
    ("foam", label)             hot-wire cut from 2 in XPS insulation board: area from its bounding box
    ("ply", label)              laser cut from 4 mm birch ply: area from its bounding box
    ("tube", stock, length_mm)  sawn from 1 m stock tube; cuts are packed onto whole tubes
    ("buy", item[, qty])        bought
    None                        an allowance already covered by the "consumables" line

Prices are US dollars for one aircraft, without shipping, tax, tools or labour. "seen" = a shop listing
found on 2026-12-24; "estimate" = a typical price that nobody has checked.
"""
import json
import math

PRICES = {  # item: (price, unit, source)
    "PETG filament": (20, "kg", "estimate"),
    "XPS board 2 in, 610 x 1220 mm": (22, "sheet", "estimate"),
    "birch ply 4 mm, 300 x 600 mm": (10, "sheet", "estimate"),
    "laminating film and tape": (15, "set", "estimate"),
    "tube 20x18": (19.25, "1 m tube", "seen: alofthobbies.com"),
    "tube 25x23": (20.99, "1 m tube", "seen: walmart.com"),
    "tube 12x10": (11, "1 m tube", "estimate"),
    "square tube 10x8": (8, "1 m tube", "estimate"),
    "aluminium rod 18 mm": (8, "piece", "estimate"),
    "motor 5055 400KV": (45, "each", "estimate"), "ESC 60A": (35, "each", "estimate"), "prop 16x10": (12, "each", "estimate"),
    "servo 17 g metal gear": (8, "each", "estimate"), "wheel set": (12, "set", "estimate"), "steel wire 4 mm": (3, "leg", "estimate"),
    "LiPo 6S 16 Ah": (138.99, "each", "seen: hobbyking.com"), "LiPo 6S 3.3 Ah": (48, "each", "estimate"),
    "Matek H743-WING V3": (130.99, "each", "seen: racedayquads.com"),
    "SpeedyBee F405 V4 stack (autopilot + 4 ESCs)": (79, "each", "seen: shop listings $70-140"),
    "GPS + compass": (25, "each", "estimate"), "ELRS receiver": (14, "each", "estimate"), "telemetry radio": (25, "each", "estimate"),
    "airspeed sensor": (30, "each", "estimate"), "fixed camera": (35, "each", "estimate"),
    "motor 2806.5 1300KV": (29.90, "each", "seen: T-Motor F90 listing"), "prop 7x4": (1.5, "each", "estimate"),
    "motor MAD 5010 330KV": (88, "each", "seen: madcomponentsusa.com"), "ESC 40A": (22, "each", "estimate"),
    "prop 18x6.1": (14, "each", "estimate"), "power module + regulator": (20, "each", "estimate"),
    "consumables (wire, plugs, screws, glue)": (25, "set", "estimate"),
}
SHEETS = {"foam": ("XPS board 2 in, 610 x 1220 mm", 610 * 1220, 0.75), "ply": ("birch ply 4 mm, 300 x 600 mm", 300 * 600, 0.98)}
FLIGHT_KIT = ("LiPo", "Matek", "SpeedyBee", "GPS", "ELRS", "telemetry", "airspeed", "fixed camera", "motor", "ESC", "prop", "servo", "power")


def tubes_needed(cuts, stock=1000.0, kerf=2.0):
    """Whole tubes for a list of cuts, longest first into the first tube with room."""
    left = []
    for c in sorted(cuts, reverse=True):
        if c > stock:
            raise ValueError(f"a {c:.0f} mm cut is longer than the {stock:.0f} mm stock")
        for i, r in enumerate(left):
            if r >= c - 1e-6:
                left[i] = r - c - kerf
                break
        else:
            left.append(stock - c - kerf)
    return len(left)


def bom(parts, extra=(), consumables=True):
    """(lines, summary). extra: [(item, qty)] not drawn in the CAD."""
    qty, area, cuts, made = {}, {}, {}, {}
    for name, p in parts.items():
        if p.make is None:
            continue
        kind, what = p.make[0], p.make[1]
        if kind == "buy":
            qty[what] = qty.get(what, 0) + (p.make[2] if len(p.make) > 2 else 1)
            continue
        made.setdefault((kind, what if kind != "tube" else f"{what} x {p.make[2]:.0f} mm"), []).append(name)
        if kind == "print":
            qty["PETG filament"] = qty.get("PETG filament", 0) + p.mass * 1.08          # 8 % supports, failed prints
        elif kind == "tube":
            cuts.setdefault(what, []).append(p.make[2])
        else:
            s = p.solid.bounding_box().size
            area[kind] = area.get(kind, 0) + s.X * max(s.Y, s.Z)
    for stock, c in cuts.items():
        qty[stock] = tubes_needed(c)
    for kind, a in area.items():
        item, sheet, use = SHEETS[kind]
        qty[item] = math.ceil(a / (sheet * use))
    for item, n in list(extra) + ([("consumables (wire, plugs, screws, glue)", 1)] if consumables else []):
        qty[item] = qty.get(item, 0) + n
    lines = []
    for item, n in qty.items():
        price, unit, src = PRICES[item]
        lines.append({"item": item, "qty": round(n, 2), "unit": unit, "unit_usd": price, "usd": round(n * price, 2), "source": src,
                      "group": "flight kit" if item.startswith(FLIGHT_KIT) else "airframe"})
    lines.sort(key=lambda r: (r["group"], -r["usd"]))
    total = sum(r["usd"] for r in lines)
    frame = sum(r["usd"] for r in lines if r["group"] == "airframe")
    seen = sum(r["usd"] for r in lines if r["source"].startswith("seen"))
    return lines, {"total_usd": round(total), "airframe_usd": round(frame), "flight_kit_usd": round(total - frame),
                   "share_from_seen_prices": round(seen / total, 2), "different_made_parts": len(made),
                   "made_pieces": sum(len(v) for v in made.values()), "print_hours_at_25_g_per_h": round(qty.get("PETG filament", 0) * 40, 0)}


def report(name, parts, extra, path):
    lines, s = bom(parts, extra)
    path.write_text(json.dumps({"aircraft": name, "summary": s, "lines": lines}, indent=1) + "\n")
    for r in lines:
        print(f"  {r['group']:10s} {r['item']:46s} {r['qty']:>6} x {r['unit_usd']:>7.2f} = {r['usd']:>7.2f}  {r['source']}")
    print("  ", s)
    return s
