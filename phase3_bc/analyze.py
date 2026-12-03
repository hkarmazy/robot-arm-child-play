"""Summarise results/runs/*.json into results/summary.md and results/learning_curves.png."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
rows = [json.loads(p.read_text()) for p in sorted((R / "runs").glob("*.json"))]
NAMES = {"ez": "E-Z", "random_toy": "Random toy", "random_loc": "Random location",
         "random_toy_mm": "Random toy, movement-matched", "random_loc_mm": "Random location, movement-matched"}
COL = {"ez": "#257de0", "random_toy": "#f47230", "random_loc": "#00b894"}
METRICS = [("single_success", "New random locations"), ("seq_ez_move_success", "E-Z-style sequences, new layouts (moves only)"),
           ("seq_random_move_success", "Random-style sequences, new layouts (moves only)")]
EXTRA = [("single_dist_cm", "median final dist, cm (new locations)"), ("single_success_outer", "success, outer ring 16-20 cm"),
         ("single_success_inner", "success, inner ring 5-10 cm"), ("seq_ez_hold_success", "E-Z seq hold bins"),
         ("single_touch", "median steps to first touch")]


def agg(ds, n, bal, key):
    v = [r[key] for r in rows if r["dataset"] == ds and r["n_sessions"] == n and r["balance"] == bal and r.get(key) is not None]
    return (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, len(v)) if v else None


sizes = sorted({r["n_sessions"] for r in rows})
lines = ["# Phase 3 results: E-Z vs random reach training", "",
         "Mean over seeds (± standard error). Success = fingertip within 1 cm at the end of the 2 s bin.", ""]
for bal in (False, True):
    bsizes = sorted({r["n_sessions"] for r in rows if r["balance"] == bal})
    if not bsizes:
        continue
    lines += [f"## {'Movement-weighted training (half moves, half holds per batch)' if bal else 'Plain training (all steps equally likely)'}", ""]
    for key, lab in METRICS + EXTRA:
        lines += [f"**{lab}**", "", "| Training data | " + " | ".join(f"{n} sessions" for n in bsizes) + " |",
                  "|---|" + "---|" * len(bsizes)]
        for ds in NAMES:
            cells = []
            for n in bsizes:
                a = agg(ds, n, bal, key)
                cells.append("" if a is None else (f"{a[0]:.3f} ± {a[1]:.3f}" if "success" in key else f"{a[0]:.2f} ± {a[1]:.2f}"))
            lines.append(f"| {NAMES[ds]} | " + " | ".join(cells) + " |")
        lines.append("")
lines += ["## Data volume (mean per seed)", "", "| Training data | sessions | bins | steps | movement steps |", "|---|---|---|---|---|"]
for ds in NAMES:
    for n in sizes:
        v = [r for r in rows if r["dataset"] == ds and r["n_sessions"] == n and not r["balance"]]
        if v:
            lines.append(f"| {NAMES[ds]} | {n} | {np.mean([r['n_bins'] for r in v]):.0f} | "
                         f"{np.mean([r['n_steps_data'] for r in v]):.0f} | {np.mean([r['n_moving'] for r in v]):.0f} |")
(R / "summary.md").write_text("\n".join(lines) + "\n")

# Learning curves: one panel per test set, x = sessions of training data (log), y = success.
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
for row, bal in enumerate((False, True)):
    for ax, (key, lab) in zip(axes[row], METRICS):
        for ds in NAMES:
            base = ds.replace("_mm", "")
            pts = [(n, *agg(ds, n, bal, key)[:2]) for n in sizes if agg(ds, n, bal, key)]
            if not pts:
                continue
            x, m, se = map(np.array, zip(*pts))
            ax.errorbar(x, m, yerr=se, color=COL[base], lw=2, marker="o", ms=6, capsize=3,
                        ls="--" if ds.endswith("_mm") else "-", label=NAMES[ds],
                        markerfacecolor="white" if ds.endswith("_mm") else COL[base])
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.set_ylim(0.45, 1.02)
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
        if row == 0:
            ax.set_title(lab, fontsize=10)
        if row == 1:
            ax.set_xlabel("child sessions in training data")
    axes[row][0].set_ylabel(("Movement-weighted training" if bal else "Plain training") + "\nsuccess rate")
axes[0][0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("Behavior-cloned reach policies: E-Z vs random training data (mean ± SE over 5 seeds)")
fig.tight_layout()
fig.savefig(R / "learning_curves.png", dpi=150)
print("\n".join(lines))
