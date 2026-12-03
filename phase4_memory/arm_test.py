"""Does session memory help the arm? Anticipatory reaching on the MuJoCo arm.

Between two reaches the arm gets a short pre-move (GUESS: 15 control steps = 0.3 s) toward the toy it
expects next, then the next toy is revealed and the IK oracle reaches it (100 steps, as in phase3_bc).
Measure: control steps from the start of the bin to first touch (within 1 cm). Lower is better.

Expectation strategies:
  stay      no pre-move (the arm waits at the toy it just held = "same toy again")
  centre    pre-move toward the middle of the toys (no expectation, just a shorter average reach)
  mostfreq  pre-move to the toy handled most so far this session (counting rule, no learning)
  memory    pre-move to the argmax of the learner's next-toy head (GRU memory)
  oracle    pre-move to the true next toy (upper bound)
Held-out sessions and toy layouts (layout seeds 900000+, as in phase3_bc tests). Toy positions are known
to the arm (GUESS: it has seen the table); the memory supplies only which toy.

    python arm_test.py --runs /home/user/runs --n_sessions 30
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

import sessions as S
from model import HoldingPlayEmbedder
sys.path.insert(0, str(S.ROOT / "phase1_arm"))
from ezarm import Reacher2DEnv, IKOracle, rollout, toy_layout

PRE_STEPS = 15


def bin_reach(env, oracle, target, qpos):
    tr = rollout(env, oracle, options={"target": tuple(target), "qpos": qpos})
    return env.data.qpos.copy(), (env.max_steps if tr["reached_at"] is None else tr["reached_at"])


def play(sess, layout, expect, rng):
    """Run one session on the arm. expect[t] = toy the arm pre-moves to after token t (None = stay)."""
    env = Reacher2DEnv(); pre = Reacher2DEnv(max_steps=PRE_STEPS); oracle, poracle = IKOracle(env), IKOracle(pre)
    q = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(*(0.9 * env.elbow_range))])
    steps, switch = [], []
    for t, toy in enumerate(sess):
        q, n = bin_reach(env, oracle, layout[toy], q)
        if t:
            steps.append(n); switch.append(toy != sess[t - 1])
        if t < len(sess) - 1 and expect[t] is not None and (isinstance(expect[t], str) or expect[t] != toy):
            goal = layout.mean(0) if isinstance(expect[t], str) else layout[expect[t]]
            rollout(pre, poracle, options={"target": tuple(goal), "qpos": q})
            q = pre.data.qpos.copy()
    return np.array(steps), np.array(switch)


def expectations(sess, kind, next_scores=None):
    if kind == "stay":
        return [None] * len(sess)
    if kind == "oracle":
        return list(sess[1:]) + [None]
    if kind == "centre":
        return ["centre"] * len(sess)
    if kind == "memory":
        return list(next_scores[:len(sess)].argmax(-1))
    c = np.zeros(32); out = []
    for t, s in enumerate(sess):
        c[s] += 1 + 1e-3 * t
        out.append(int(c.argmax()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--n_sessions", type=int, default=30)
    ap.add_argument("--pattern", default="*_logit_appealon_s*.pt")
    a = ap.parse_args()
    runs = Path(a.runs)
    app = S.appearance()
    res = {}
    for cond in ("ez", "sieve"):
        sess = S.make_sessions(cond, a.n_sessions, 777, True)   # held-out sessions, shared by all strategies
        layouts = [toy_layout(n=32, seed=900000 + i) for i in range(a.n_sessions)]
        X, Y, L = S.views(sess, app, "test", np.random.default_rng(5))
        for kind in ("stay", "centre", "mostfreq", "oracle"):
            st, sw = zip(*[play(s, lay, expectations(s, kind), np.random.default_rng(i))
                           for i, (s, lay) in enumerate(zip(sess, layouts))])
            st, sw = np.concatenate(st), np.concatenate(sw)
            res[f"{cond}/{kind}"] = dict(steps=float(st.mean()), steps_switch=float(st[sw].mean()), n=int(len(st)))
            print(cond, kind, res[f"{cond}/{kind}"], flush=True)
        for pt in sorted(runs.glob(a.pattern)):
            m = HoldingPlayEmbedder(); m.load_state_dict(torch.load(pt)); m.eval()
            with torch.no_grad():
                ns = m(torch.from_numpy(X))["next_scores"].numpy()
            st, sw = zip(*[play(s, lay, expectations(s, "memory", ns[i]), np.random.default_rng(i))
                           for i, (s, lay) in enumerate(zip(sess, layouts))])
            st, sw = np.concatenate(st), np.concatenate(sw)
            res[f"{cond}/memory/{pt.stem}"] = dict(steps=float(st.mean()), steps_switch=float(st[sw].mean()), n=int(len(st)))
            print(cond, pt.stem, res[f"{cond}/memory/{pt.stem}"], flush=True)
    (runs / "arm_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
