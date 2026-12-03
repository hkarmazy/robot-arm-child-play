"""Train and test one learner run.

    python train.py --cond ez --seed 100 --out runs

cond: ez | sieve (which sampler made the training sessions). Every token named (Study A setting).
Section 5 settings: Adam 1e-3, batch 64 sessions, 300 epochs, statistics refreshed every epoch, 200 sessions.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sessions as S
from model import HoldingPlayEmbedder, HoldingAttractorLoss, consolidate

FREQ_TOYS = np.arange(9)          # toys 0-8: highest appeal (frequent under E-Z), as in ICDL objects 0-8


def batches(n, bs, rng):
    p = rng.permutation(n)
    return [p[i:i + bs] for i in range(0, n, bs)]


@torch.no_grad()
def run(model, X, chunk=64):
    outs = [model(torch.from_numpy(X[i:i + chunk])) for i in range(0, len(X), chunk)]
    T = X.shape[1]
    return {k: np.concatenate([F.pad(o[k], (0, 0, 0, T - o[k].shape[1])).numpy() for o in outs]) for k in outs[0]}


def macro(pred, y, toys=None):
    toys = np.unique(y) if toys is None else toys
    a = [np.mean(pred[y == k] == k) for k in toys if np.any(y == k)]
    return float(np.mean(a))


def evaluate(model, sess, app, rng, keep=False):
    X, Y, L = S.views(sess, app, "test", rng)
    o = run(model, X)
    m = Y >= 0
    y = Y[m]; pc = o["scores"][m].argmax(-1)
    # alone: every view as its own one-token session
    oa = run(model, X[m][:, None, :], chunk=4096)
    pa = oa["scores"][:, 0].argmax(-1)
    rare = np.setdiff1d(np.arange(32), FREQ_TOYS)
    r = dict(ctx=macro(pc, y), alone=macro(pa, y),
             ctx_freq=macro(pc, y, FREQ_TOYS), ctx_rare=macro(pc, y, rare),
             alone_freq=macro(pa, y, FREQ_TOYS), alone_rare=macro(pa, y, rare),
             lean_freq=float(np.isin(pc, FREQ_TOYS).mean()), true_freq_share=float(np.isin(y, FREQ_TOYS).mean()))
    r["gain"] = r["ctx"] - r["alone"]; r["gain_rare"] = r["ctx_rare"] - r["alone_rare"]
    # next toy (positions t with a t+1)
    nm = np.zeros_like(m)
    for b, l in enumerate(L):
        nm[b, :l - 1] = True
    ny = np.roll(Y, -1, 1)[nm]
    pn = o["next_scores"][nm].argmax(-1)
    last = Y[nm]
    # baseline: most frequent toy so far in this session (ties -> most recent)
    fs = []
    for b, l in enumerate(L):
        c = np.zeros(32)
        for t in range(l - 1):
            c[Y[b, t]] += 1 + 1e-3 * t
            fs.append(c.argmax())
    # the same two baselines using the learner's own beliefs (its in-context guesses), as the arm would have to
    P = np.full_like(Y, -1); P[m] = pc
    fb = []
    for b, l in enumerate(L):
        c = np.zeros(32)
        for t in range(l - 1):
            c[P[b, t]] += 1 + 1e-3 * t
            fb.append(c.argmax())
    r.update(next_repeat_belief=float(np.mean(P[nm] == ny)), next_mostfreq_belief=float(np.mean(np.array(fb) == ny)))
    r.update(next_acc=float(np.mean(pn == ny)), next_repeat_base=float(np.mean(last == ny)),
             next_mostfreq_base=float(np.mean(np.array(fs) == ny)),
             next_switch_acc=float(np.mean((pn == ny)[ny != last])) if np.any(ny != last) else float("nan"))
    if keep:
        keep_n = int(m[:100].sum())   # first 100 sessions only, float16, to keep files small
        r["_arrays"] = {k: (v[:keep_n].astype(np.float16) if v.dtype.kind == "f" else v[:keep_n]) for k, v in dict(y=y, emb_alone=oa["emb"][:, 0], out_alone=oa["out"][:, 0], out_ctx=o["out"][m],
                            emb_ctx=o["emb"][m], scores_ctx=o["scores"][m], scores_alone=oa["scores"][:, 0]).items()}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["ez", "sieve"], required=True)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--n_train", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--compensation", default="logit", choices=["logit", "none"])
    ap.add_argument("--appeal", default="on", choices=["on", "off"])
    ap.add_argument("--views", default="fresh", choices=["bank", "fresh"])
    ap.add_argument("--sessions", default="fixed", choices=["fixed", "fresh"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    appeal = a.appeal == "on"
    app = S.appearance()
    train_s = S.make_sessions(a.cond, a.n_train, a.seed, appeal)
    tests = {c: S.make_sessions(c, a.n_test, a.seed + 10_000, appeal) for c in ("ez", "sieve")}
    model = HoldingPlayEmbedder()
    loss_fn = HoldingAttractorLoss(compensation=a.compensation)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    _, Y0, L0 = S.views(train_s, app, "train", rng)
    freq, trans = consolidate(model, Y0, Y0, L0)
    loss_fn.set_stats(freq, trans)
    log = []; t0 = time.time()
    for ep in range(a.epochs):
        if a.sessions == "fresh" and ep:   # GUESS option: the arm keeps playing, new sessions every epoch
            train_s = S.make_sessions(a.cond, a.n_train, a.seed + 100_000 * ep, appeal)
        X, Y, L = S.views(train_s, app, "train", rng, fresh=a.views == "fresh")
        for idx in batches(len(train_s), 64, rng):
            T = L[idx].max()
            o = model(torch.from_numpy(X[idx, :T]))
            loss, parts = loss_fn(o, torch.from_numpy(Y[idx, :T]))
            opt.zero_grad(); loss.backward(); opt.step()
        freq, trans = consolidate(model, Y, Y, L)     # every token named: beliefs are the names
        loss_fn.set_stats(freq, trans)
        if ep % 25 == 0 or ep == a.epochs - 1:
            log.append(dict(epoch=ep, **parts, links=int((loss_fn.W > 0).sum()) // 2))
            print(a.cond, a.seed, log[-1], f"{time.time() - t0:.0f}s", flush=True)
    res = {"cond": a.cond, "seed": a.seed, "compensation": a.compensation, "appeal": a.appeal,
           "train_freq": freq.tolist(), "log": log}
    arrays = {}
    for c, sess in tests.items():
        r = evaluate(model, sess, app, np.random.default_rng(a.seed + 1), keep=True)
        arrays.update({f"{c}_{k}": v for k, v in r.pop("_arrays").items()})
        res[f"test_{c}"] = r
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.cond}_{a.compensation}_appeal{a.appeal}{a.tag}_s{a.seed}"
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{tag}_acts.npz", **arrays)
    torch.save(model.state_dict(), out / f"{tag}.pt")
    print(json.dumps({k: v for k, v in res.items() if k.startswith("test")}, indent=1))


if __name__ == "__main__":
    main()
