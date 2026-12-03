"""Basin depth as robustness: how much extra noise a toy's view takes before the learner names another toy.

For each toy, 100 fresh test views (prototype + the usual noise). For each view we fix one extra noise
direction n and grow it: x + eps * n, eps = 0, 0.5, ..., 12 (the usual view noise is 6). The flip level is
the first eps at which the learner's answer (image alone, no session context) is no longer the toy.
Views already wrong at eps = 0 count as 0. Toy depth = mean flip level. Secondary: margin to the nearest
other toy's prototype in the image embedding (analyze.depth).

    python basin_robustness.py --runs results/runs --out results
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sessions as S
from model import HoldingPlayEmbedder
from analyze import depth, spearman, ms

EPS = np.arange(0, 12.01, 0.5)


@torch.no_grad()
def flip_levels(model, app, rng, n_views=100):
    y = np.repeat(np.arange(32), n_views)
    x = app["proto"][y] + app["sigma"] * rng.normal(0, 1, (len(y), S.FEAT)).astype(np.float32)
    n = rng.normal(0, 1, x.shape).astype(np.float32)
    flip = np.full(len(y), EPS[-1] + 0.5)          # never flipped within range
    flip_g = flip.copy()                           # same, but answer = nearest toy centre in the embedding
    done = np.zeros(len(y), bool); done_g = done.copy()
    emb0 = None
    for e in EPS:
        o = model(torch.from_numpy((x + e * n).astype(np.float32))[:, None, :])
        z = o["emb"][:, 0].numpy()
        if emb0 is None:
            emb0 = z; C = np.stack([z[y == k].mean(0) for k in range(32)])
        wrong = o["scores"][:, 0].argmax(-1).numpy() != y
        flip[wrong & ~done] = e; done |= wrong
        wg = ((z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1) != y
        flip_g[wg & ~done_g] = e; done_g |= wg
    per_toy = np.array([flip[y == k].mean() for k in range(32)])
    per_toy_g = np.array([flip_g[y == k].mean() for k in range(32)])
    return per_toy, depth(emb0, y), per_toy_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs"); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    app = S.appearance()
    rows, fig, axs = [], *plt.subplots(1, 2, figsize=(10, 4))
    colors = {"ez": "#c2410c", "sieve": "#1d4ed8"}
    res = {}
    for cond in ("ez", "sieve"):
        rho_f, rho_m, ff, fr, mf, mr, rho_fam, rho_g, gf, gr = [], [], [], [], [], [], [], [], [], []
        for i, f in enumerate(sorted(Path(a.runs).glob(f"{cond}_logit_appealon_s*.json"))):
            r = json.loads(f.read_text()); freq = np.array(r["train_freq"])
            m = HoldingPlayEmbedder(); m.load_state_dict(torch.load(str(f).replace(".json", ".pt"))); m.eval()
            fl, mg, fg = flip_levels(m, app, np.random.default_rng(r["seed"] + 7))
            rho_g.append(spearman(fg, freq)); gf.append(fg[:9].mean()); gr.append(fg[9:].mean())
            rho_f.append(spearman(fl, freq)); rho_m.append(spearman(mg, freq))
            ff.append(fl[:9].mean()); fr.append(fl[9:].mean()); mf.append(mg[:9].mean()); mr.append(mg[9:].mean())
            # within look-alike family (toy k is in family k % 8): rank frequency against depth inside each family
            rf = [spearman(fl[np.arange(32) % 8 == g], freq[np.arange(32) % 8 == g]) for g in range(8)]
            rho_fam.append(np.nanmean(rf))
            axs[0].scatter(freq, fl, s=8, alpha=.5, color=colors[cond], label=f"trained {cond}" if i == 0 else None)
            axs[1].scatter(freq, mg, s=8, alpha=.5, color=colors[cond], label=f"trained {cond}" if i == 0 else None)
        res[cond] = dict(rho_flip_emb=rho_g, rho_flip=rho_f, rho_margin=rho_m, rho_flip_within_family=rho_fam)
        rows.append(f"| {cond} | {ms(rho_f)} | {ms(ff)} | {ms(fr)} | {ms(rho_fam)} | {ms(rho_g)} | {ms(gf)} | {ms(gr)} | {ms(rho_m)} | {ms(mf)} | {ms(mr)} |")
    for ax, t in zip(axs, ("noise needed to flip the answer", "margin to nearest other toy")):
        ax.set_xscale("log"); ax.set_xlabel("toy frequency in training"); ax.set_ylabel(t); ax.legend()
    fig.tight_layout(); fig.savefig(Path(a.out) / "basin_robustness.png", dpi=150)
    md = ["# Basin depth as robustness (image alone, logit runs, 5 seeds each)", "",
          "Flip level = extra noise (in units where a normal view has noise 6) at which the learner's answer changes. "
          "Flip in embedding: same, but the answer is the nearest toy centre in the image embedding, so the classifier's "
          "per-toy biases play no part. "
          "rho = Spearman correlation with training frequency across the 32 toys. Frequent = toys 0-8.", "",
          "| trained | rho(flip, freq) | flip frequent | flip rare | rho within look-alike families | rho(flip in embedding, freq) | emb flip frequent | emb flip rare | rho(margin, freq) | margin frequent | margin rare |",
          "|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    (Path(a.out) / "basin_robustness.md").write_text("\n".join(md) + "\n")
    (Path(a.out) / "basin_robustness.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
