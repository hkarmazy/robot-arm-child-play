"""Train one memory (or no-memory) reach learner and test it without the simulator.

    python train_reach.py --cond ez --n_sessions 75 --seed 0 --memory on --out runs

Training sessions come from the 75 child triplets (first n_sessions of a seeded order), toy layouts
change every session (as in phase3_bc). Fresh views and fresh vision noise every epoch.
Tests: 200 held-out sessions of each kind (ez, sieve) on new layouts, 0.3 s of nothing extra.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from reach_memory import ReachMemory, make_data, unroll, TOUCH_CM, NOISE_CM
import sessions as S


def evaluate(model, D, freq_log):
    with torch.no_grad():
        _, rec = unroll(model, D, np.arange(len(D["L"])), train=False)
    Y, L, true, seen = D["Y"], D["L"], D["true"], D["seen"]
    R = rec["belief"].shape[1]
    m = Y[:, :R] >= 0
    err = np.linalg.norm(rec["belief"] - true[:, :R], axis=-1)
    err_seen = np.linalg.norm(seen[:, :R] - true[:, :R], axis=-1)
    # visit number of each reach's toy within the session (1 = first time), and repeat (same toy as last reach)
    visit = np.zeros_like(Y[:, :R]); rep = np.zeros_like(m)
    for b in range(len(L)):
        c = {}
        for r in range(L[b]):
            c[Y[b, r]] = c.get(Y[b, r], 0) + 1; visit[b, r] = c[Y[b, r]]
            rep[b, r] = r > 0 and Y[b, r] == Y[b, r - 1]
    succ = err < TOUCH_CM
    out = dict(success=float(succ[m].mean()), success_seen_only=float((err_seen < TOUCH_CM)[m].mean()),
               err_cm=float(err[m].mean()), err_seen_cm=float(err_seen[m].mean()),
               success_moves=float(succ[m & ~rep].mean()), id_acc=float((rec["scores"].argmax(-1) == Y[:, :R])[m].mean()))
    by_visit = {}
    for v in (1, 2, 3, 4, 6, 10):
        sel = m & (visit >= v) if v in (10,) else m & (visit == v)
        if sel.any():
            by_visit[str(v)] = dict(success=float(succ[sel].mean()), n=int(sel.sum()))
    out["by_visit"] = by_visit
    # by reach index within the session (learning curve within a session)
    pos = np.arange(R)[None].repeat(len(L), 0)
    out["by_position"] = {f"{a}-{b}": float(succ[m & (pos >= a) & (pos < b)].mean())
                          for a, b in ((0, 10), (10, 30), (30, 60), (60, 120), (120, 180)) if (m & (pos >= a) & (pos < b)).any()}
    return out, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["ez", "sieve"], required=True)
    ap.add_argument("--n_sessions", type=int, default=75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--memory", choices=["on", "off"], default="on")
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    app = S.appearance()
    model = ReachMemory(memory=a.memory == "on")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # the training sessions: fixed set (same children, same toy choices, same layouts), as the arm's history
    base = S.make_sessions(a.cond, 75, a.seed, appeal=True)[: a.n_sessions]
    cnt = np.bincount(np.concatenate(base), minlength=32) + 1.0
    freq_log = torch.tensor(np.log(cnt / cnt.sum()), dtype=torch.float32)   # learner's own counts (all reaches named)
    t0 = time.time(); log = []
    D = None
    for u in range(a.updates):
        if u % 25 == 0:   # new views and new vision noise of the same sessions
            D = make_data(a.cond, 75, a.seed, app, np.random.default_rng([a.seed, u]), layout_base=a.seed * 1000)
            keep = np.arange(a.n_sessions)
        idx = rng.choice(keep, min(a.batch, len(keep)), replace=len(keep) < a.batch)
        (lw, lc), _ = unroll(model, D, idx, freq_log)
        loss = lw + lc
        opt.zero_grad(); loss.backward(); opt.step()
        if u % 100 == 0 or u == a.updates - 1:
            log.append(dict(update=u, where=float(lw), cls=float(lc)))
            print(a.cond, a.n_sessions, a.seed, a.memory, log[-1], f"{time.time() - t0:.0f}s", flush=True)
    res = dict(cond=a.cond, n_sessions=a.n_sessions, seed=a.seed, memory=a.memory, log=log,
               train_freq=(cnt / cnt.sum()).tolist())
    acts = {}
    for c in ("ez", "sieve"):
        T = make_data(c, 200, 50_000 + a.seed, app, np.random.default_rng(99), layout_base=900_000)
        r, rec = evaluate(model, T, freq_log)
        res[f"test_{c}"] = r
        if c == "ez":
            m = T["Y"][:, :rec["out"].shape[1]] >= 0
            acts = dict(y=T["Y"][:, :m.shape[1]][m], out=rec["out"][m].astype(np.float16), emb=rec["emb"][m].astype(np.float16))
        print(c, {k: v for k, v in r.items() if not isinstance(v, dict)}, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.cond}_n{a.n_sessions}_s{a.seed}_mem{a.memory}"
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    torch.save(model.state_dict(), out / f"{tag}.pt")
    np.savez_compressed(out / f"{tag}_acts.npz", **acts)


if __name__ == "__main__":
    main()
