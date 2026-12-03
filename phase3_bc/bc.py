"""Behavior cloning in plain numpy: MLP policy, Adam, closed-loop evaluation, probe activations.

Pure numpy so it runs anywhere (no PyTorch needed). The network is small (12 -> 256 -> 256 -> 2),
so CPU training takes well under a minute per policy.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase1_arm"))
sys.path.insert(0, str(HERE.parent / "ez_reach"))

from ezarm import Reacher2DEnv, IKOracle, toy_layout  # noqa: E402

MAX_DQ = 0.12
# Fixed observation scaling, the same for every condition, so no condition gets its own
# normalisation (GUESS: these are round numbers near the oracle data's spread).
# obs = cos q (2), sin q (2), qdot (2), tip xy (2), target xy (2), target - tip (2)
OBS_SCALE = np.array([1, 1, 1, 1, 3, 3, .13, .13, .13, .13, .1, .1], np.float32)


class MLP:
    def __init__(self, sizes=(12, 256, 256, 2), seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]

    def params(self):
        return self.W + self.b

    def forward(self, x, keep=False):
        hs = [x / OBS_SCALE]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            hs.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return hs if keep else hs[-1]

    def hidden(self, x):
        """Hidden-layer activations (post-ReLU) for the representation analysis."""
        hs = self.forward(x.astype(np.float32), keep=True)
        return hs[1:-1]

    def act(self, obs):
        return np.clip(self.forward(obs[None].astype(np.float32))[0] * MAX_DQ, -MAX_DQ, MAX_DQ)

    def grads(self, x, y, w):
        hs = self.forward(x, keep=True)
        err = hs[-1] - y
        loss = float((w[:, None] * err ** 2).sum() / w.sum() / y.shape[1])
        d = 2 * w[:, None] * err / w.sum() / y.shape[1]
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ d
            gb[i] = d.sum(0)
            if i:
                d = (d @ self.W[i].T) * (hs[i] > 0)
        return loss, gW + gb

    def save(self, path, **meta):
        np.savez(path, *self.W, *self.b, n=len(self.W), **meta)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = int(z["n"]); m = cls.__new__(cls)
        m.W = [z[f"arr_{i}"] for i in range(n)]
        m.b = [z[f"arr_{n + i}"] for i in range(n)]
        return m


def train(obs, act, moving, steps=30000, batch=256, lr=1e-3, seed=0, balance=False, log_every=1000):
    """Same optimiser, batch, steps and schedule for every condition.

    balance=False: every step of the data is equally likely to be sampled (holds dominate, ~70%).
    balance=True:  each batch is half movement steps, half hold steps.
    """
    rng = np.random.default_rng(seed)
    net = MLP(seed=seed)
    P = net.params()
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    b1, b2, eps = 0.9, 0.999, 1e-8
    y_all = act / MAX_DQ
    mv_idx, hd_idx = np.flatnonzero(moving), np.flatnonzero(moving == 0)
    w = np.ones(batch, np.float32)
    curve = []
    for t in range(1, steps + 1):
        if balance:
            idx = np.concatenate([rng.choice(mv_idx, batch // 2), rng.choice(hd_idx, batch - batch // 2)])
        else:
            idx = rng.integers(0, len(act), batch)
        loss, G = net.grads(obs[idx], y_all[idx], w)
        a_t = lr * 0.5 * (1 + np.cos(np.pi * t / steps))  # cosine decay
        for p, g, mi, vi in zip(P, G, m, v):
            mi *= b1; mi += (1 - b1) * g
            vi *= b2; vi += (1 - b2) * g * g
            p -= a_t * (mi / (1 - b1 ** t)) / (np.sqrt(vi / (1 - b2 ** t)) + eps)
        if t % log_every == 0:
            curve.append((t, loss))
    return net, np.array(curve)


# ---------------- evaluation ----------------

def run_bin(env, policy, target, qpos=None, seed=None):
    opts = {"target": tuple(target)}
    if qpos is not None:
        opts["qpos"] = qpos
    obs, info = env.reset(seed=seed, options=opts)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy.act(obs))
        done = term or trunc
    return info["success"], info["distance"], (env.max_steps if info["reached_at"] is None else info["reached_at"])


def test_suites(seed=12345, n_single=500, n_sessions=10, max_bins=60):
    """Fixed test sets, identical for every policy. Held-out: new targets, new toy layouts, new schedules."""
    from ez_reach import load_triplets, EZSampler, SieveSampler, generate_series
    rng = np.random.default_rng(seed)
    env = Reacher2DEnv()
    single = [(env.sample_target(rng), np.array([rng.uniform(-np.pi, np.pi),
                                                 rng.uniform(*(0.9 * env.elbow_range))]))
              for _ in range(n_single)]
    trip = load_triplets(HERE.parent / "ez_reach" / "data" / "child_triplets.csv")
    pick = rng.choice(len(trip), n_sessions, replace=False)
    seqs = {"ez": [], "random": []}
    for i, ti in enumerate(pick):
        p = trip[ti]
        toys = toy_layout(n=32, seed=900000 + i)  # layouts never used in training
        start = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(*(0.9 * env.elbow_range))])
        for name, S in (("ez", EZSampler), ("random", SieveSampler)):
            ser = [o for o in generate_series(S(p.N, p.S, rng=np.random.default_rng(rng.integers(2**63))), p.T)
                   if o is not None][:max_bins]
            seqs[name].append((start, [toys[o] for o in ser], ser))
    return {"single": single, "seq_ez": seqs["ez"], "seq_random": seqs["random"]}


def evaluate(policy, suites, seed=0):
    env = Reacher2DEnv()
    out = {}
    r = [run_bin(env, policy, tg, q0, seed=seed + k) for k, (tg, q0) in enumerate(suites["single"])]
    radius = np.array([np.linalg.norm(tg) for tg, _ in suites["single"]])
    out["single"] = dict(success=np.array([x[0] for x in r]), dist=np.array([x[1] for x in r]),
                         touch=np.array([x[2] for x in r]), radius=radius)
    for name in ("seq_ez", "seq_random"):
        succ, dist, touch, hold = [], [], [], []
        for start, targets, ids in suites[name]:
            q = start
            prev = None
            for tg, oid in zip(targets, ids):
                s, d, t = run_bin(env, policy, tg, q)
                q = env.data.qpos.copy()   # chain from where the POLICY ended, errors carry over
                succ.append(s); dist.append(d); touch.append(t); hold.append(oid == prev)
                prev = oid
        out[name] = dict(success=np.array(succ), dist=np.array(dist), touch=np.array(touch), hold=np.array(hold))
    return out


def probe_set(seed=4242, n_poses=8):
    """Common states for representation analysis: oracle reaches to each of 32 toys on one held-out
    layout, from n_poses start poses. Labels: toy id, step, moving flag, target xy."""
    from ezarm import rollout
    rng = np.random.default_rng(seed)
    env = Reacher2DEnv(); oracle = IKOracle(env)
    toys = toy_layout(n=32, seed=777777)
    obs, toy, step, moving = [], [], [], []
    for k in range(32):
        for j in range(n_poses):
            q0 = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(*(0.9 * env.elbow_range))])
            tr = rollout(env, oracle, seed=int(rng.integers(2**31)), options={"target": tuple(toys[k]), "qpos": q0})
            ra = tr["reached_at"] or 100
            keep = np.r_[np.arange(0, min(ra, 100), 2), np.arange(ra, 100, 10)]  # all reach phase, some hold
            obs.append(tr["obs"][keep]); toy.append(np.full(len(keep), k)); step.append(keep)
            moving.append(keep < ra)
    return dict(obs=np.concatenate(obs).astype(np.float32), toy=np.concatenate(toy),
                step=np.concatenate(step), moving=np.concatenate(moving), toys_xy=toys)
