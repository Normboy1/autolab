"""AI Grand Prix toolkit for AeroSim Lab.

What the organizers published (VADR-TS-002 and team reports, see docs/aigp.md)
is mirrored here so code written against the lab carries over:

* ``spec``      camera intrinsics, gate geometry, interface constants
* ``courses``   AIGP-style random courses (for training and unseen-course tests)
* ``vision``    orange-gate detector and PnP on the 640x360 onboard camera
* ``estimator`` IMU + gate-sighting position/velocity filter (no GPS, no position telemetry)
* ``pilot``     gate-to-gate guidance that outputs attitude+thrust or CTBR commands
* ``links``     the same interface in-process (fast) or over MAVLink/UDP like the DCL sim
* ``server``    a DCL-style simulator front end for the lab (MAVLink 14550, video 5600)
* ``racer``     the whole stack: camera -> detector -> estimator -> pilot -> commands
"""
from . import courses, spec  # noqa: F401
