"""Check the oracle across the workspace: success rate, steps, final error."""
import argparse
import numpy as np
from ezarm import Reacher2DEnv, IKOracle, rollout

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=2000)
args = p.parse_args()

env = Reacher2DEnv()
oracle = IKOracle(env)
res = [rollout(env, oracle, seed=i) for i in range(args.n)]
succ = np.array([r["success"] for r in res])
steps = np.array([r["steps"] for r in res])
dist = np.array([r["final_distance"] for r in res])
tg = np.array([r["target"] for r in res]); rad = np.linalg.norm(tg, axis=1)
print(f"episodes: {args.n}")
print(f"success rate: {succ.mean():.3%}")
print(f"steps to success (median / 95th pct): {np.median(steps[succ]):.0f} / {np.percentile(steps[succ], 95):.0f}")
print(f"final distance on failures (mm): {np.round(1000 * dist[~succ], 1)[:20]}")
for lo, hi in [(0.05, 0.1), (0.1, 0.15), (0.15, 0.2)]:
    m = (rad >= lo) & (rad < hi)
    print(f"  radius {lo:.2f}-{hi:.2f} m: n={m.sum()}, success {succ[m].mean():.3%}")
np.savez("oracle_eval.npz", success=succ, steps=steps, dist=dist, target=tg)
