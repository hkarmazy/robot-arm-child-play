# Phase 4: a session memory for the arm (ICDL learner on E-Z play)

First version (2026-12-02). Rebuilds the `sg_logit_adjust` learner from Hadar's
`logit_adjust_shuffled_graph.md` in PyTorch and feeds it the arm's play sessions (E-Z or Sieve toy
choices, 75 child triplets, as in `phase3_bc`). Nothing is pushed anywhere.

## What the arm learns
One token = one reach to a toy (one non-idle child bin). The learner sees what the toy looks like at
each reach and keeps a GRU memory of the session. It is trained to name the toy (all tokens named,
Study A setting) with logit adjustment and attraction between linked toys, exactly as in sections 2 to 5
of the doc (446k-parameter network, Adam 1e-3, batch 64, 300 epochs, 200 fixed sessions, statistics
refreshed every epoch). One addition: a next-toy head on the (detached) GRU state, doc section 8 point 2.

## Results (5 seeds per condition, test on 300 new sessions; full tables in `results/summary.md`)

**Recognition.** E-Z-trained memory: 72.1% in context vs 69.5% alone. Sieve-trained: 70.7% vs 69.1%.
The context gain is small (+2.6 points), far from the ICDL +23. E-Z-trained memory applied to random
(Sieve) sessions drops to 60.0%, so it did learn E-Z structure and relies on it.

**Logit adjustment works as in ICDL.** Rare toys in context 70.0% with it vs 66.4% without; lean toward
frequent answers 40.1% (true share 41.3%) with it vs 44.4% without.

**Valleys: frequent toys sit in deeper basins, only after E-Z training.** Basin depth (margin to the
nearest other toy's centre, relative to spread) correlates with training frequency at rho = 0.55 ± 0.10
across the 32 toys after E-Z training, 0.08 ± 0.08 after Sieve training (image-alone embedding).
Frequent toys 0.144 vs rare 0.112 (E-Z), 0.124 vs 0.119 (Sieve). Plot: `results/basin_depth.png`.
Caveat: Sieve gives nearly flat toy frequencies (2.6 to 3.9%), so this cannot yet separate "E-Z
structure" from "frequency skew".

**Next toy and the arm.** The next-toy head is 16.9% correct on E-Z sessions, the same as simple counts
on the learner's own guesses (17.5% "same toy again", 16.9% "most handled so far"). On the MuJoCo arm,
a 0.3 s pre-move toward the expected toy gives 20.8 steps to touch with E-Z memory vs 20.9 staying put,
20.5 with the counting rule, 10.8 with perfect foresight. So the memory adds nothing over counting yet.

**Why the gain is small (my reading).** E-Z sequences carry little "what comes next" information beyond
repeats and recency: even with true labels the best simple predictor is 21%. The ICDL graph gives ~5
likely successors per toy. Repeats help naming a little; they do not tell the arm where to go next.

## Basin depth as robustness (2026-12-02, `basin_robustness.py`, `results/basin_robustness.md`)
For each toy, grow extra noise on its views until the answer changes (normal view noise = 6). Three
read-outs, 5 seeds each, rho = correlation with training frequency across the 32 toys:

| trained | classifier flip: frequent / rare (rho) | embedding flip: frequent / rare (rho) | margin (rho) |
|---|---|---|---|
| E-Z | 6.66 / 5.47 (0.43) | 6.36 / 5.85 (0.42) | 0.51 |
| Sieve | 7.11 / 5.31 (0.59) | 6.26 / 6.19 (0.09) | 0.16 |

Recommended measure: the **embedding flip** (answer = nearest toy centre in the image embedding). The
classifier flip also rewards frequent toys after Sieve training, whose frequencies are nearly flat (2.6 to
3.8%), so it mixes in the classifier's per-toy bias rather than the shape of the space (cause not yet
pinned down). The toys themselves are not built unequal: an ideal nearest-prototype reader flips at 6.5
(frequent) vs 6.2 (rare).

## Guesses (please check)
1. **Global toy appeal** (confirmed by Hadar 2026-12-02: core toys stay frequent across sessions). E-Z's favourite toy differs every session, so across sessions every toy would be
   equally frequent. I name each session's k-th new toy by a draw from a global Zipf appeal ranking
   (exponent 1/1.8). E-Z dynamics are untouched. Off with `--appeal off`.
2. **Synthetic toy views.** No camera yet: 512-d vectors, 8 look-alike families of 4, noise set so one
   view alone is ~66% correct. My first try drew views from a finite bank (450 per toy, as in the CIFAR
   split); the network memorised it (46% correct, `results/first_try_bank_views/`), so views are now
   fresh every encounter (`--views fresh`, default).
3. GRU reads the current view; next-toy head is extra and does not train the learner.
4. Arm test: 0.3 s pre-move, toy positions known, 30 held-out sessions on new layouts.
5. Basin depth: see "Basin depth as robustness" below (Hadar, 2026-12-02: not a critical measure).

## Files
`sessions.py` (sessions, appeal, views), `model.py` (network, loss, learner's statistics), `train.py`
(one run), `arm_test.py` (pre-move test on the arm), `analyze.py` (tables and plot).
`results/runs/`: JSON per run, weights (`.pt`), test activations for the logit runs.

    python train.py --cond ez --seed 100 --out runs        # ~10 min on one CPU thread
    python arm_test.py --runs runs --n_sessions 30
    python analyze.py --runs runs --out results
Needs torch, mujoco, gymnasium, matplotlib.
