"""Tables and plots for phase 5.  python analyze_reach.py --runs /home/user/p5runs --out results"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase4_memory"))
from analyze import depth, spearman, ms  # noqa: E402

COL = {"ez": "#c2410c", "sieve": "#1d4ed8"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", default="results")
    a = ap.parse_args(); runs, out = Path(a.runs), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(f.read_text()) | {"_f": f} for f in sorted(runs.glob("*_n*_s*_mem*.json"))]
    L = ["# Phase 5: memory of the arm's own reaches", "",
         "Success = believed toy position within 1 cm of the real one (what the motor policy then reaches). "
         "Without memory the arm can only use what it sees (2 cm noise): about 12%.", ""]
    for test in ("ez", "sieve"):
        L += [f"## Test: {test} sessions (200 held-out sessions, new layouts)", "",
              "| trained on | sessions | memory | success | error cm | 1st visit | 2nd | 3rd | 4th | 6th | 10th+ | toy named |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in ("ez", "sieve"):
            for mem in ("on", "off"):
                for n in (3, 10, 30, 75):
                    g = [r[f"test_{test}"] for r in R if r["cond"] == c and r["memory"] == mem and r["n_sessions"] == n]
                    if not g:
                        continue
                    bv = lambda k: ms([x["by_visit"][k]["success"] for x in g if k in x["by_visit"]])
                    L.append(f"| {c} | {n} | {mem} | {ms([x['success'] for x in g])} | {ms([x['err_cm'] for x in g])} | "
                             + " | ".join(bv(k) for k in ("1", "2", "3", "4", "6", "10")) + f" | {ms([x['id_acc'] for x in g])} |")
        L.append("")
    # plots: success by visit (n=75), success vs number of training sessions
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ks = ["1", "2", "3", "4", "6", "10"]
    for c in ("ez", "sieve"):
        for test, ls in (("ez", "-"), ("sieve", "--")):
            g = [r[f"test_{test}"] for r in R if r["cond"] == c and r["memory"] == "on" and r["n_sessions"] == 75]
            if g:
                axs[0].plot(range(len(ks)), [np.mean([x["by_visit"][k]["success"] for x in g]) for k in ks], ls,
                            color=COL[c], marker="o", label=f"trained {c}, tested {test}")
            pts = [(n, np.mean([r[f"test_{test}"]["success"] for r in R if r["cond"] == c and r["memory"] == "on" and r["n_sessions"] == n]))
                   for n in (3, 10, 30, 75) if any(r["cond"] == c and r["memory"] == "on" and r["n_sessions"] == n for r in R)]
            if pts:
                axs[1].plot(*zip(*pts), ls, color=COL[c], marker="o", label=f"trained {c}, tested {test}")
    axs[0].axhline(0.12, color="gray", lw=1, ls=":"); axs[0].text(0, 0.135, "no memory", color="gray", fontsize=8)
    axs[0].set_xticks(range(len(ks)), ["1st", "2nd", "3rd", "4th", "6th", "10th+"]); axs[0].set_xlabel("visit to the same toy within a session")
    axs[0].set_ylabel("reach success"); axs[0].set_title("Within a session (75 training sessions)")
    axs[1].set_xscale("log"); axs[1].set_xticks([3, 10, 30, 75], ["3", "10", "30", "75"]); axs[1].set_xlabel("training sessions")
    axs[1].set_ylabel("reach success"); axs[1].set_title("Across sessions"); axs[1].axhline(0.12, color="gray", lw=1, ls=":")
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "reach_success.png", dpi=150)
    # valleys in the reach embedding (the space the memory is read through)
    L += ["## Valleys in the reach embedding (75 sessions, memory on, E-Z test sessions)", "",
          "Margin to the nearest other toy, relative to spread (see phase4). rho = correlation with training frequency across toys.", "",
          "| trained | space | rho(depth, freq) | depth frequent (0-8) | depth rare |", "|---|---|---|---|---|"]
    for c in ("ez", "sieve"):
        for sp in ("emb", "out"):
            rho, df, dr = [], [], []
            for r in R:
                if r["cond"] == c and r["memory"] == "on" and r["n_sessions"] == 75:
                    A = np.load(str(r["_f"]).replace(".json", "_acts.npz"))
                    d = depth(A[sp], A["y"]); fr = np.array(r["train_freq"])
                    rho.append(spearman(d, fr)); df.append(np.nanmean(d[:9])); dr.append(np.nanmean(d[9:]))
            if rho:
                L.append(f"| {c} | {sp} | {ms(rho)} | {ms(df)} | {ms(dr)} |")
    arm = runs / "arm_reach_test.json"
    if arm.exists():
        A = json.loads(arm.read_text())
        L += ["", "## On the MuJoCo arm (20 held-out sessions, phase3 motor policy reaches the believed position)", "",
              "| test | learner | touched | steps to touch (100 = never) | 1st visit | 2nd | 3rd | 5th | 10th+ |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in A.items():
            t, nm = k.split("/", 1)
            L.append(f"| {t} | {nm} | {v['success']:.3f} | {v['steps']:.1f} | " + " | ".join(f"{v['by_visit'].get(x, float('nan')):.2f}" for x in ("1", "2", "3", "5", "10")) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
