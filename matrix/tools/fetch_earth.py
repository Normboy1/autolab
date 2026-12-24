"""Download the public-domain Earth data the Matrix globe uses (once) into matrix/data/.

    .venv/bin/python matrix/tools/fetch_earth.py

  earth.jpg          NASA Blue Marble Next Generation, July, topography + bathymetry shading, 5400x2700
  elevation.npy      land elevation (m), int16, 10800x5400 (~3.7 km cells) from NASA's GEBCO_08 topography
                     image (grey 0..255 = 0..6400 m; the image is a visualisation, so heights are good to
                     about +-25 m plus the model's own error)
  elevation_web.png  2048x1024 copy for the browser's terrain shading

Sources: NASA Earth Observatory / Visible Earth (public domain). GEBCO_08 grid by GEBCO.
"""
import os
import sys
import urllib.request

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
BASE = "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng"
FILES = {
    "earth.jpg": f"{BASE}/bmng-topography-bathymetry/july/world.topo.bathy.200407.3x5400x2700.jpg",
    "topography_21600.jpg": f"{BASE}/topography/gebco_08_rev_elev_21600x10800.jpg",
}


def fetch(name, url):
    path = os.path.join(DATA, name)
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path
    print("downloading", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "matrix-sim/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    os.replace(path + ".part", path)
    return path


def main():
    import cv2
    os.makedirs(DATA, exist_ok=True)
    for n, u in FILES.items():
        fetch(n, u)
    topo = cv2.imread(os.path.join(DATA, "topography_21600.jpg"), cv2.IMREAD_GRAYSCALE)
    if topo is None:
        sys.exit("could not read the topography image")
    z = cv2.resize(topo, (10800, 5400), interpolation=cv2.INTER_AREA).astype(np.float32) * (6400.0 / 255.0)
    # the ocean is 0 in this image; keep it at -1 m so "water" can be told apart from low land
    earth = cv2.imread(os.path.join(DATA, "earth.jpg"))
    e = cv2.resize(earth, (10800, 5400), interpolation=cv2.INTER_AREA).astype(np.int16)
    water = (e[:, :, 0] > e[:, :, 2] + 12) & (e[:, :, 0] > e[:, :, 1]) & (z < 30)       # blue-dominant, low
    z[water] = -1.0
    np.save(os.path.join(DATA, "elevation.npy"), np.round(z).astype(np.int16))
    web = cv2.resize(topo, (2048, 1024), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(DATA, "elevation_web.png"), web)
    print("wrote", DATA, "land fraction", round(float((~water).mean()), 3))


if __name__ == "__main__":
    main()
