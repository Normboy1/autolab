"""YOUR flight software. Edit this file, then press RESTART in the viewer, or run the test flights:

    .venv/bin/python -m boeing.app --fsw boeing/my_fsw.py
    .venv/bin/python -m boeing.check --fsw boeing/my_fsw.py

It starts very simple: hold the wings level and the nose steady, with fixed thrust. It ignores the targets, so it
fails most test flights. Fix them one at a time. fsw.py is a complete worked example.
"""
from boeing.aircraft import Commands


class FlightSoftware:
    name = "my flight software"

    def __init__(self):
        self.pitch = None
        self.throttle = None
        self.warnings = []                                    # text to show on the display

    def step(self, s, targets, dt):
        if self.pitch is None:                                # remember how we were flying at the start
            self.pitch, self.throttle = s["pitch_deg"], s["n1"][0]

        # Feedback: push against the error, and against the rate so it doesn't overshoot.
        elevator = 0.05 * (self.pitch - s["pitch_deg"]) - 0.06 * s["pitch_rate"]
        aileron = 0.04 * (0 - s["roll_deg"]) - 0.05 * s["roll_rate"]
        rudder = -0.05 * s["yaw_rate"]

        # Next steps to try:
        #   1. altitude:  error = targets["alt_ft"] - s["alt_ft"]            -> change the pitch you hold
        #   2. speed:     the middle value of s["airspeed_kt"] vs targets["speed_kt"] -> move the throttle
        #   3. heading:   targets["heading_deg"] - s["heading_deg"]          -> bank up to 25 degrees
        #   4. failures:  what if one airspeed sticks, or an engine stops?
        return Commands(aileron=aileron, elevator=elevator, rudder=rudder, throttle=(self.throttle, self.throttle))
