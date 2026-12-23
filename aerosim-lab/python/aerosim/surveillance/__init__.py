"""Camera-only autonomous surveillance for fixed-wing and quadplane UAVs in the open world.

targets     people and vehicles that move about the world (roads, apron, fields)
camera      one body-fixed camera (side-looking, oblique): render, project, label, geolocate
perception  detectors (YOLO trained on onboard frames, or the segmentation oracle) and a target tracker
guidance    experts with privileged target truth: coverage patrol, standoff orbit, hover follow
policy      the learned camera-only tracking policy (imitation / DAgger from the experts)
mission     patrol-and-report, find-and-follow and vehicle-tracking missions on the Stork and Stork VTOL
"""
