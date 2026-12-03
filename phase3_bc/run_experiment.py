"""Train and test behavior-cloning policies for every condition, data size and seed.

Datasets (built from gen_data.py output for one data seed):
  ez, random_toy, random_loc        session-matched: same child sessions, all their bins
  random_toy_mm, random_loc_mm      movement-matched: in each session, keep the random condition's bins
                                    in order until its movement steps reach E-Z's count for that session

Every policy: same MLP, Adam, lr 1e-3 cosine, batch 256, same number of updates (--steps).

    python run_experiment.py --data <dir with seed0..seed4> --out results --workers 4
"""
import argparse
import json
import os
from itertools import product
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from bc import train, evaluate, test_suites, probe_set, MLP  # noqa: E402

DATASETS = ["ez", "random_toy", "random_loc", "random_toy_mm", "random_loc_mm"]
KEYS = ("obs", "act", "moving", "session", "bin")


def load(data_dir, seed, name, sessions):
    base = name.replace("_mm", "")
    d = np.load(Path(data_dir) / f"seed{seed}" / f"{base}.npz")
    keep = np.isin(d["session"], sessions)
    out = {k: d[k][keep] for k in KEYS}
    if name.endswith("_mm"):
        ez = np.load(Path(data_dir) / f"seed{seed}" / "ez.npz")
        mask = np.zeros(len(out["act"]), bool)
        for s in sessions:
            budget = int(ez["moving"][ez["session"] == s].sum())
            idx = np.flatnonzero(out["session"] == s)
            # cumulative movement steps at the END of each bin; keep bins until the budget is met
            bins = out["bin"][idx]
            mv_per_bin = np.bincount(bins, weights=out["moving"][idx], minlength=bins.max() + 1 if len(bins) else 0)
            cum = np.cumsum(mv_per_bin)
            n_bins = int(np.searchsorted(cum, budget) + 1) if budget > 0 else 0
            mask[idx[bins < n_bins]] = True
        out = {k: v[mask] for k, v in out.items()}
    return out


def job(args):
    data_dir, out_dir, name, n_sess, seed, balance, steps = args
    tag = f"{name}_n{n_sess}_s{seed}_{'bal' if balance else 'all'}"
    res_path = Path(out_dir) / "runs" / f"{tag}.json"
    if res_path.exists():
        return json.loads(res_path.read_text())
    order = np.random.default_rng(1000 + seed).permutation(75)
    sessions = order[:n_sess]
    d = load(data_dir, seed, name, sessions)
    net, curve = train(d["obs"], d["act"], d["moving"], steps=steps, seed=seed, balance=balance)
    r = evaluate(net, SUITES)
    net.save(Path(out_dir) / "models" / f"{tag}.npz")
    summ = dict(tag=tag, dataset=name, n_sessions=n_sess, seed=seed, balance=balance,
                n_steps_data=int(len(d["act"])), n_moving=int(d["moving"].sum()),
                n_bins=int(len(np.unique(d["session"].astype(np.int64) * 10000 + d["bin"]))),
                final_loss=float(curve[-1, 1]))
    for k, v in r.items():
        summ[f"{k}_success"] = float(v["success"].mean())
        summ[f"{k}_dist_cm"] = float(np.median(v["dist"]) * 100)
        summ[f"{k}_touch"] = float(np.median(v["touch"]))
        if "hold" in v:
            mv = ~v["hold"]
            summ[f"{k}_move_success"] = float(v["success"][mv].mean())
            summ[f"{k}_hold_success"] = float(v["success"][~mv].mean()) if (~mv).any() else None
        if k == "single":
            for lo, hi, lab in ((0.05, 0.10, "inner"), (0.10, 0.16, "middle"), (0.16, 0.20, "outer")):
                m = (v["radius"] >= lo) & (v["radius"] < hi)
                summ[f"single_success_{lab}"] = float(v["success"][m].mean())
    summ["loss_curve"] = curve.tolist()
    res_path.write_text(json.dumps(summ))
    print(tag, {k: round(summ[f'{k}_success'], 3) for k in r}, flush=True)
    return summ


def init():
    global SUITES
    SUITES = test_suites()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--sizes", type=int, nargs="+", default=[3, 10, 30, 75])
    ap.add_argument("--balanced-sizes", type=int, nargs="+", default=[10, 75])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True); (out / "models").mkdir(exist_ok=True)
    jobs = [(a.data, a.out, n, s, sd, False, a.steps) for n, s, sd in product(DATASETS, a.sizes, a.seeds)]
    jobs += [(a.data, a.out, n, s, sd, True, a.steps) for n, s, sd in product(DATASETS, a.balanced_sizes, a.seeds)]
    jobs.sort(key=lambda j: (j[3] != 75, j[4]))  # full-size runs first
    with Pool(a.workers, initializer=init) as p:
        rows = p.map(job, jobs, chunksize=1)
    (out / "summary.json").write_text(json.dumps(rows))
