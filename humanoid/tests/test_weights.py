"""Runs without MuJoCo: the trained network that ships with the project is whole."""
import os

import numpy as np

WALK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "walk.npz")


def test_network_takes_56_numbers_and_gives_15():
    with np.load(WALK) as f:
        w = [f[f"W{i}"] for i in range(len(f.files) // 2)]
        assert all(np.isfinite(f[k]).all() for k in f.files)
    assert w[0].shape[1] == 56 and w[-1].shape[0] == 15
    assert all(a.shape[0] == b.shape[1] for a, b in zip(w, w[1:]))
