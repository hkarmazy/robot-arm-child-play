"""Hidden-layer activations of trained policies on one common probe set (for the embedding / valley analysis).

Probe = oracle reaches to all 32 toys of one held-out layout from 8 start poses (reach phase every
2nd step, hold phase every 10th). Labels saved alongside: toy id, step in bin, moving flag, toy xy.

    python probe_activations.py --models results/models --out results/activations --pattern "*_n75_s0_*"
Writes probe.npz once and <model>.npz with h1, h2 (float16, states x 256) per policy.
Recompute for any other saved model the same way; weights are in results/models.
"""
import argparse
from pathlib import Path

import numpy as np

from bc import MLP, probe_set

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="results/models")
ap.add_argument("--out", default="results/activations")
ap.add_argument("--pattern", default="*_n75_s0_*")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
pf = out / "probe.npz"
if not pf.exists():
    np.savez(pf, **probe_set())
probe = np.load(pf)
for mp in sorted(Path(a.models).glob(a.pattern + ".npz")):
    h = MLP.load(mp).hidden(probe["obs"])
    np.savez_compressed(out / mp.name, **{f"h{i + 1}": x.astype(np.float16) for i, x in enumerate(h)})
    print(mp.name, [x.shape for x in h])
