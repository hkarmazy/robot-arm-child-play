"""Fixed toy positions on the table: one reach target per toy.

GUESS: toys are spread at random but fixed spots across the reachable annulus,
at least 3 cm apart so the 1 cm success zones never overlap. Same seed -> same layout.
"""
import numpy as np


def toy_layout(n=32, r_min=0.05, r_max=0.20, min_gap=0.03, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        r = np.sqrt(rng.uniform(r_min ** 2, r_max ** 2)); th = rng.uniform(-np.pi, np.pi)
        p = np.array([r * np.cos(th), r * np.sin(th)])
        if all(np.linalg.norm(p - q) >= min_gap for q in pts):
            pts.append(p)
    return np.array(pts)
