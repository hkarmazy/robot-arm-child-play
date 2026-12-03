"""Phase 3 data: oracle demonstrations for three training conditions, 75 child sessions each.

Conditions (one play session per child triplet, same 2 s bins as phase1_arm):
  ez          E-Z picks which of 32 toys to reach in each bin.
  random_toy  Sieve: same toys, same S gate, but each pick is uniformly random.
  random_loc  Same bins as random_toy (identical timing), but every reach goes to a fresh
              uniformly random point on the table instead of a toy.

One toy layout per session, shared by ez and random_toy (ezarm.toy_layout, seed = data seed * 1000 + session).
Each bin = one 100-step episode (reach, then hold). Idle bins (no pick) are skipped: the arm waits in place.
Chained: each bin starts where the previous one ended. First bin of a session starts from a random pose.

Output (one .npz per condition): obs, act, session, bin, object_id (-1 for random_loc),
moving (1 if the step is before first touch), target.

    python gen_data.py --seed 0 --out data/seed0
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase1_arm"))
sys.path.insert(0, str(HERE.parent / "ez_reach"))

from ezarm import Reacher2DEnv, IKOracle, rollout, toy_layout  # noqa: E402
from ez_reach import load_triplets, EZSampler, SieveSampler, generate_series  # noqa: E402

TRIPLETS = HERE.parent / "ez_reach" / "data" / "child_triplets.csv"


def schedules(seed, triplets):
    """Per session: E-Z object series and Sieve object series (None = idle bin)."""
    root = np.random.default_rng(seed)
    out = []
    for p in triplets:
        ez = generate_series(EZSampler(p.N, p.S, rng=np.random.default_rng(root.integers(2**63))), p.T)
        sv = generate_series(SieveSampler(p.N, p.S, rng=np.random.default_rng(root.integers(2**63))), p.T)
        out.append((ez, sv))
    return out


def run_session(env, oracle, targets, object_ids, rng):
    buf = {k: [] for k in ("obs", "act", "bin", "object_id", "moving", "target")}
    qpos = None
    n_ok = 0
    for b, (tgt, oid) in enumerate(zip(targets, object_ids)):
        opts = {"target": tuple(tgt)}
        if qpos is not None:
            opts["qpos"] = qpos
        tr = rollout(env, oracle, seed=int(rng.integers(2**31)), options=opts)
        qpos = env.data.qpos.copy()
        T = len(tr["act"])
        ra = T if tr["reached_at"] is None else tr["reached_at"]
        mv = np.zeros(T, np.int8)
        mv[:ra] = 1  # steps before first touch (reached_at counts steps taken)
        buf["obs"].append(tr["obs"].astype(np.float32))
        buf["act"].append(tr["act"].astype(np.float32))
        buf["bin"].append(np.full(T, b, np.int32))
        buf["object_id"].append(np.full(T, oid, np.int16))
        buf["moving"].append(mv)
        buf["target"].append(np.tile(np.asarray(tgt, np.float32), (T, 1)))
        n_ok += bool(tr["success"])
    return {k: np.concatenate(v) for k, v in buf.items()}, n_ok, len(targets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sessions", type=int, default=None)
    a = ap.parse_args()
    triplets = load_triplets(TRIPLETS)[: a.max_sessions]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = Reacher2DEnv(); oracle = IKOracle(env)
    sched = schedules(a.seed, triplets)
    for cond in ("ez", "random_toy", "random_loc"):
        rng = np.random.default_rng([a.seed, ("ez", "random_toy", "random_loc").index(cond)])
        parts, ok, n = [], 0, 0
        for s, (ez, sv) in enumerate(sched):
            toys = toy_layout(n=32, seed=a.seed * 1000 + s)
            series = [o for o in (ez if cond == "ez" else sv) if o is not None]
            if cond == "random_loc":
                tg = [env.sample_target(rng) for _ in series]
                ids = [-1] * len(series)
            else:
                tg = [toys[o] for o in series]
                ids = series
            if not series:
                continue
            d, k, m = run_session(env, oracle, tg, ids, rng)
            d["session"] = np.full(len(d["act"]), s, np.int16)
            parts.append(d); ok += k; n += m
        arr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez(out / f"{cond}.npz", **arr)
        print(f"seed {a.seed} {cond}: {n} bins, oracle ok {ok / n:.2%}, {len(arr['act'])} steps, "
              f"{int(arr['moving'].sum())} moving", flush=True)


if __name__ == "__main__":
    main()
