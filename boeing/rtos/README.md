# Simulated FreeRTOS

FreeRTOS is a small real-time operating system: it decides which task runs on a processor at each moment. This folder has a simulated
one, so the 767 flight program can run as real-time tasks without a board.

```
.venv/bin/python -m boeing.rtos.demo                                  # timelines: healthy, and with each failure
.venv/bin/python -m boeing.app --fsw boeing/rtos/flight_rtos.py       # fly it; Failures now includes task failures
.venv/bin/python -m boeing.check --fsw boeing/rtos/flight_rtos.py     # the eight test flights
.venv/bin/python -m boeing.rtos.conformance                           # compare with the real FreeRTOS kernel
```

| Part | What it is |
|---|---|
| [`app/flight_tasks.c`](app/flight_tasks.c) | The flight program as five tasks. Ordinary FreeRTOS code: **edit this one** |
| [`sim/kernel.c`](sim/kernel.c) | The simulated kernel: same function names and rules as FreeRTOS, on simulated time |
| [`test/conformance.c`](test/conformance.c) | Ten small programs that show the rules, run on both kernels |
| [`real/`](real/) | Settings to build the same code with the real FreeRTOS kernel on this computer |

## The tasks

| Task | Priority | Every | Work | |
|---|---|---|---|---|
| MONITOR | 5 | 10 ms | 0.1 ms | Watchdog: no finished frame for 60 ms, so hand back control |
| SENSORS | 4 | 20 ms | 1.5 ms | Read sensors, send them through a queue |
| CONTROL | 3 | 20 ms | 3 ms | Run the control laws. Must finish within 10 ms of the sensor reading |
| SELFTEST | 2 | 100 ms | 25 ms | Long, unimportant work |
| DISPLAY | 1 | 40 ms | 5 ms | Shares data with CONTROL behind a mutex |

Work times are invented, sized for a small microcontroller.

## Things to try

- **Priority inversion.** Turn on "Mutex without priority inheritance". DISPLAY holds the lock, SELFTEST keeps DISPLAY from running, and
  CONTROL, more important than both, waits: frames come in late. The Mars Pathfinder lander kept resetting in 1997 for this reason.
  With inheritance DISPLAY borrows CONTROL's priority (amber in the viewer) and gets out of the way.
- **Hang.** CONTROL loops for ever. Only MONITOR and SENSORS outrank it, and the watchdog hands back the aeroplane.
- **Break the schedule.** Raise SELFTEST's priority to 4 in `plan[]`, press RESTART, and see what happens to the deadline.
- **Calculate first.** `response_times()` in [`flight_rtos.py`](flight_rtos.py) works out each task's worst case on paper: 8.6 ms for CONTROL.
  The most seen in the simulation is 8.1 ms.

## How it works, and its limits

Simulated time stands still while your code runs and moves only in `board_work(us)`, which says how long the code would take on the board.
Every run is therefore exactly the same. A task that loops without blocking or calling `board_work` is reported after five seconds.

The conformance test checks scheduling, time slices, queues, timeouts, mutexes, inheritance and notifications against FreeRTOS 11.1.0.
The real kernel runs as a program on this computer, where the timer isn't exact, so each part must match in most of nine runs.

Not simulated: interrupts and the `FromISR` calls, stack overflow, memory limits, software timers, several processor cores. The real timing of
`fc.c` on a board is unknown until it runs on one. That is still the next step: `flight_tasks.c` and `fc.c` move over as they are, and
`board.h` lists what you must supply.
