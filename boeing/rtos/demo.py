"""Watch the tasks run, healthy and with each task failure.

    .venv/bin/python -m boeing.rtos.demo
"""
from boeing.aircraft import B767

from .flight_rtos import FlightSoftware, response_times


def chart(t, ms):
    """One row per task, one column per ms: # running, + running with a priority lent through a mutex."""
    rows = [[" "] * ms for _ in t["names"]]
    for a, b, k, prio in t["runs"]:
        for c in range(int(a // 1000), min(ms, int(-(-b // 1000)))):
            rows[k][c] = "+" if prio > t["priorities"][k] else "#"
    return "\n".join(f"  {n:<9}|{''.join(r)}|" for n, r in zip(t["names"], rows))


def run(fault=None, seconds=4.0):
    sim, f = B767(alt_ft=10000, cas_kt=250), FlightSoftware()
    for k in range(int(seconds * 100)):
        if k == 200 and fault:
            f.faults.add(fault)
        if k % 2 == 0:
            cmd = f.step(sim.sensors(), {"alt_ft": 10000, "speed_kt": 250, "heading_deg": 0, "flaps": 0}, 0.02)
        sim.step(cmd, 0.01)
    return f


def main():
    for fault, label in [(None, "Healthy"), *FlightSoftware.FAULTS.items()]:
        f = run(fault)
        t = f.tasks(100_000)
        print(f"\n{label}\n{chart(t, 100)}\n   {t['frames']} frames, {t['late']} late, slowest {t['worst_us'] / 1000:.1f} ms of {t['deadline_us'] / 1000:.0f} allowed"
              + (", watchdog took over" if t["tripped"] else ""))
        if not fault:
            print("   worst case by calculation: " + ", ".join(f"{n} {r / 1000:.1f} ms" for n, r in response_times(f.plan).items()))
    print("\n   each column is 1 ms; + means running with priority lent through the mutex")


if __name__ == "__main__":
    main()
