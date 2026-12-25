# 767 lab flight program in C

The autopilot from [`../fsw.py`](../fsw.py) rebuilt the way avionics software is built: written requirements, C code that traces to
them, tests that come from them, and one command that proves it all still holds. Simulation only. It follows the shape of
DO-178C, the airliner software standard, but it is practice, not certified software.

```
.venv/bin/python -m boeing.ofp.verify                           # everything below, about 5 s
.venv/bin/python -m boeing.ofp.mutate                           # plant bugs, see if the tests notice, about 1 min
.venv/bin/python -m boeing.app --fsw boeing/ofp/ofp.py          # fly it
```

| File | What it is |
|---|---|
| [`requirements.toml`](requirements.toml) | 6 system requirements, 26 software requirements |
| [`src/fc.c`](src/fc.c), [`fc.h`](src/fc.h) | The program: C99, no heap, no I/O, 50 Hz. Tags like `[HLR-005]` trace code to requirements |
| [`test/test_fc.c`](test/test_fc.c) | Unit checks, each named after the requirement it proves |
| [`verify.py`](verify.py) | Strict build, static analysis, memory checks, unit checks, MC/DC coverage, timing, test flights, traceability |
| [`mutate.py`](mutate.py) | Measures the tests themselves by planting bugs |

`verify` writes `runs/boeing/verification.md`: every requirement, how it was verified, and the result.

**Coverage is not enough.** The first version of these tests had 100% MC/DC coverage, the measure DO-178C asks of the most critical
software, yet caught only 117 of 263 planted bugs. Stall protection could have pushed the nose the wrong way unnoticed.

## Your turn: HLR-022

Flap speed limits are agreed but not built. Take the requirement through the whole process yourself:

1. Read HLR-022 in `requirements.toml`. Which speed should the code use, and what should happen just at each limit?
2. Write the checks first in `test_fc.c`, named `"HLR-022"`: at each limit, 1 kt above it, and with flaps already out while speeding up.
   Run `verify` and watch them fail.
3. Write the code in `control()` in `fc.c`, in a small function with `[HLR-022]` in the comment above it.
4. Delete `status = "open"`. Run `verify` until it passes, then `mutate` to see whether your checks are any good.
5. Fly it: pick flaps 30 at 250 kt, slow down, and watch the flaps come out in stages.

## What a real program would add

Low-level requirements and design documents, independent review of every item, MISRA C checking with a qualified tool, tests on the
target computer, worst-case timing on that computer (the time here is measured on a desktop), and a safety assessment that sets how
strict all of this must be.
