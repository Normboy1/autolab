"""Python client for the real-time surveillance server (standard library only).

    from aerosim.surveillance.client import UAVClient
    uav = UAVClient("http://localhost:8765")
    uav.takeoff(); uav.patrol(auto_follow="person")
    for t in uav.stream(): print(t["state"], t["tracks"])      # 10 Hz telemetry
    uav.follow(3); uav.look(-540, -835); uav.rtl()
"""
import json
import urllib.request


class UAVClient:
    def __init__(self, url="http://127.0.0.1:8765", timeout=5.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def state(self, truth=False):
        with urllib.request.urlopen(self.url + "/api/state" + ("?truth=1" if truth else ""), timeout=self.timeout) as r:
            return json.loads(r.read())

    def stream(self, truth=False):
        with urllib.request.urlopen(self.url + "/api/stream" + ("?truth=1" if truth else "")) as r:
            for line in r:
                if line.startswith(b"data: "):
                    yield json.loads(line[6:])

    def command(self, cmd, **kw):
        return self._post("/api/command", {"cmd": cmd, **kw})

    def takeoff(self, alt=None):
        return self.command("takeoff", **({"alt": alt} if alt else {}))

    def patrol(self, box=None, auto_follow="none", alt=None):
        kw = {"auto_follow": auto_follow}
        if box:
            kw["box"] = box
        if alt:
            kw["alt"] = alt
        return self.command("patrol", **kw)

    def track_vehicle(self):
        return self.command("track_vehicle")

    def goto(self, n, e, alt=None, radius=None):
        kw = {"n": n, "e": e}
        if alt:
            kw["alt"] = alt
        if radius:
            kw["radius"] = radius
        return self.command("goto", **kw)

    def follow(self, track="nearest", hover=False, cls=None):
        kw = {"track": track, "hover": hover}
        if cls:
            kw["cls"] = cls
        return self.command("follow", **kw)

    def look(self, n, e):
        return self.command("look", n=n, e=e)

    def camera_auto(self):
        return self.command("gimbal", mode="auto")

    def zoom(self, hfov="auto"):
        return self.command("zoom", hfov=hfov)

    def hold(self):
        return self.command("hold")

    def rtl(self):
        return self.command("rtl")

    def reset(self, airframe=None, weather=None, seed=None):
        return self._post("/api/reset", {k: v for k, v in (("airframe", airframe), ("weather", weather), ("seed", seed)) if v})

    def time_scale(self, scale):
        return self._post("/api/time_scale", {"scale": scale})
