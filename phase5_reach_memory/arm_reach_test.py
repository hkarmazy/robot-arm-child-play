"""Closed-loop test on the MuJoCo arm: memory picks where to reach, the phase3 motor policy reaches.

For each held-out session (new toy layouts, new views, 2 cm vision noise):
  belief = learner(memory of this session's own reaches, current view, seen position)
  the phase3 behaviour-cloning policy (trained on random locations, 75 sessions, seed 0) is given the
  belief as its target; the simulator's real target is the true toy. 100 control steps per reach.
  Touch = fingertip within 1 cm at any step; it reveals the toy's true position. The outcome of the
  ARM'S OWN reach (touched, where the hand is) goes into the memory.
Also: the same with perfect knowledge of the toy position (upper bound).

    python arm_reach_test.py --runs /home/user/p5runs --n_sessions 20
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

from reach_memory import ReachMemory, make_data, CM
import sessions as S

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase3_bc"))
from bc import MLP  # noqa: E402
from ezarm import Reacher2DEnv  # noqa: E402

MOTOR = ROOT / "phase3_bc" / "results" / "models" / "random_loc_n75_s0_all.npz"


def reach(env, motor, true_xy, belief_xy, q):
    obs, info = env.reset(options={"target": tuple(true_xy), "qpos": q})
    done = False
    while not done:
        o = obs.copy(); o[8:10] = belief_xy; o[10:12] = belief_xy - o[6:8]
        obs, _, term, trunc, info = env.step(motor.act(o))
        done = term or trunc
    touched = info["reached_at"] is not None
    steps = env.max_steps if info["reached_at"] is None else info["reached_at"]
    hand = true_xy if touched else env.fingertip
    return touched, steps, hand, env.data.qpos.copy()


@torch.no_grad()
def play(model, D, b, motor, rng, perfect=False):
    env = Reacher2DEnv()
    L = D["L"][b]
    q = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(*(0.9 * env.elbow_range))])
    h = torch.zeros(1, 256); model.reset_store()
    res = []; counts = {}
    for r in range(L):
        x = torch.from_numpy(D["X"][b:b + 1, r]); seen = torch.from_numpy(D["seen"][b:b + 1, r])
        true = D["true"][b, r]
        e, out, sc, belief = model.step(h, x, seen)
        bxy = true / CM if perfect else belief[0].numpy() / CM
        touched, steps, hand, q = reach(env, motor, true / CM, bxy, q)
        toy = int(D["Y"][b, r]); counts[toy] = counts.get(toy, 0) + 1
        res.append((touched, steps, counts[toy], r > 0 and toy == D["Y"][b, r - 1]))
        h = model.update(h, e, seen, torch.tensor([float(touched)]), torch.from_numpy((hand * CM).astype(np.float32))[None],
                         torch.tensor([min(steps / 100, 1.0)], dtype=torch.float32), torch.tensor([True]))
    return res


def summary(rows):
    t = np.array([r[0] for r in rows]); s = np.array([r[1] for r in rows]); v = np.array([r[2] for r in rows])
    rep = np.array([r[3] for r in rows])
    out = dict(success=float(t.mean()), steps=float(s.mean()), success_moves=float(t[~rep].mean()), n=len(rows))
    out["by_visit"] = {str(k): float(t[(v == k) if k < 10 else (v >= k)].mean()) for k in (1, 2, 3, 5, 10) if np.any(v == k) or k == 10}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--n_sessions", type=int, default=20)
    ap.add_argument("--pattern", default="*_n75_s*_mem*.pt")
    a = ap.parse_args()
    motor = MLP.load(MOTOR); app = S.appearance()
    res = {}
    for cond in ("ez", "sieve"):
        D = make_data(cond, a.n_sessions, 70_000, app, np.random.default_rng(123), layout_base=950_000)
        for pt in sorted(Path(a.runs).glob(a.pattern)) + ["perfect"]:
            name = "perfect" if pt == "perfect" else pt.stem
            m = ReachMemory(memory=("memoff" not in name)) if pt == "perfect" or True else None
            if pt != "perfect":
                m.load_state_dict(torch.load(pt)); m.eval()
            rows = []
            for b in range(a.n_sessions):
                rows += play(m, D, b, motor, np.random.default_rng(b), perfect=pt == "perfect")
            res[f"{cond}/{name}"] = summary(rows)
            print(cond, name, res[f"{cond}/{name}"], flush=True)
    (Path(a.runs) / "arm_reach_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
