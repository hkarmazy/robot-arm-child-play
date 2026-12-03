"""Summarise runs: recognition, next-toy prediction, basin depth, arm test. Writes results/summary.md and plots.

    python analyze.py --runs /home/user/runs --out results

Basin depth (GUESS, a first operational version of "valley"): for each toy, over its test views,
mean of (distance to the nearest other toy's centre - distance to its own centre), divided by the mean
distance to its own centre. Deeper = views fall well inside their own basin. Computed on `emb` of views
alone (image only) and on `out` in context (image in its session). Centres are the mean of the toy's test views.
"""
import argparse, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def depth(Z, y):
    Z = Z.astype(np.float32)
    toys = np.unique(y)
    C = np.stack([Z[y == k].mean(0) for k in toys])
    D = np.sqrt(((Z[:, None, :] - C[None]) ** 2).sum(-1))
    pos = np.searchsorted(toys, y)
    own = D[np.arange(len(y)), pos]
    D[np.arange(len(y)), pos] = np.inf
    margin = (D.min(1) - own)
    out = np.full(32, np.nan)
    for i, k in enumerate(toys):
        out[k] = margin[y == k].mean() / own[y == k].mean()
    return out


def spearman(a, b):
    ok = ~np.isnan(a) & ~np.isnan(b)
    ra = np.argsort(np.argsort(a[ok])); rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def ms(v):
    v = np.array(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="results")
    ap.add_argument("--variant", default="logit_appealon")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); out.mkdir(exist_ok=True, parents=True)
    R = {}
    for f in sorted(runs.glob(f"*_{a.variant}_s*.json")):
        r = json.loads(f.read_text()); R.setdefault(r["cond"], []).append((f, r))
    lines = [f"# Memory learner on arm play sessions ({a.variant})", ""]
    keys = ["ctx", "alone", "gain", "ctx_rare", "alone_rare", "gain_rare", "ctx_freq", "lean_freq", "true_freq_share",
            "next_acc", "next_repeat_belief", "next_mostfreq_belief", "next_repeat_base", "next_mostfreq_base", "next_switch_acc"]
    for test in ("ez", "sieve"):
        lines += [f"## Test sessions: {test}", "", "| measure | " + " | ".join(f"trained {c} (n={len(R[c])})" for c in R) + " |",
                  "|---|" + "---|" * len(R)]
        for k in keys:
            lines.append(f"| {k} | " + " | ".join(ms([r[f'test_{test}'][k] for _, r in R[c]]) for c in R) + " |")
        lines.append("")
    # basins
    lines += ["## Basin depth vs how often the toy was met in training (E-Z test sessions)", "",
              "Spearman correlation across the 32 toys between basin depth and training frequency, and mean depth of frequent (0-8) vs rare (9-31) toys.", "",
              "| trained | space | rho(depth, freq) | depth frequent | depth rare |", "|---|---|---|---|---|"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    colors = {"ez": "#c2410c", "sieve": "#1d4ed8"}
    for c in R:
        for sp, ax in (("emb_alone", axs[0]), ("out_ctx", axs[1])):
            rho, df, dr = [], [], []
            for f, r in R[c]:
                A = np.load(str(f).replace(".json", "_acts.npz"))
                d = depth(A[f"ez_{sp}"], A["ez_y"]); fr = np.array(r["train_freq"])
                rho.append(spearman(d, fr)); df.append(np.nanmean(d[:9])); dr.append(np.nanmean(d[9:]))
                ax.scatter(fr, d, s=8, color=colors[c], alpha=.5, label=f"trained {c}" if f == R[c][0][0] else None)
            lines.append(f"| {c} | {sp} | {ms(rho)} | {ms(df)} | {ms(dr)} |")
            ax.set_title({"emb_alone": "image alone (emb)", "out_ctx": "image in its session (out)"}[sp])
            ax.set_xscale("log"); ax.set_xlabel("toy frequency in training"); ax.set_ylabel("basin depth")
    axs[0].legend(); fig.tight_layout(); fig.savefig(out / "basin_depth.png", dpi=150)
    lines.append("")
    arm = runs / "arm_test.json"
    if arm.exists():
        A = json.loads(arm.read_text())
        lines += ["## Arm: steps to first touch after a 0.3 s pre-move (lower is better)", "",
                  "| test sessions | strategy | all reaches | reaches to a new toy |", "|---|---|---|---|"]
        for test in ("ez", "sieve"):
            for kind in ("stay", "centre", "mostfreq", "oracle"):
                if f"{test}/{kind}" in A:
                    v = A[f"{test}/{kind}"]; lines.append(f"| {test} | {kind} | {v['steps']:.1f} | {v['steps_switch']:.1f} |")
            for c in ("ez", "sieve"):
                v = [x for k, x in A.items() if k.startswith(f"{test}/memory/{c}_{a.variant}")]
                if v:
                    lines.append(f"| {test} | memory trained {c} (n={len(v)}) | {ms([x['steps'] for x in v])} | {ms([x['steps_switch'] for x in v])} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
