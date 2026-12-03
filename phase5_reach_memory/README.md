# Phase 5: the embedding memory inside the arm's reach loop

First version (2026-12-02). Hadar's point: phase4 was the ICDL recognition task on made-up images, not
reaching. Here the memory sits inside the reach loop and learns from the arm's own reaches.

## Set-up
- **What the arm experiences each reach:** what the toy looks like (phase4 synthetic view, no camera
  yet), where it *sees* the toy (true position + 2 cm vision noise, GUESS; touching needs 1 cm), and
  afterwards what its own reach produced: touched or not, where the hand ended (a touch reveals the
  true position, GUESS), how long it took.
- **Memory:** ICDL embedding (view -> 64-d) and GRU (256) over the session's reaches, plus a store of
  past reaches read by similarity in the learned embedding and closeness of the seen positions.
  (A first pilot with the GRU state alone did not learn to use past reaches in 1,500 updates.)
- **Policy:** a belief head reads [memory, current view, seen position] and says where the toy is; the
  phase3 motor policy (MLP, trained on random locations) reaches there. ICDL identity head with logit
  adjustment names the toy.
- **Learning from its own reaches:** the outcome stored in memory is what the arm's own belief
  produced, during training and test. No-memory control: same network, memory zeroed.
- E-Z vs random (Sieve) sessions, 75 child triplets, confirmed global toy appeal, new toy layout each
  session, training on 3/10/30/75 sessions, 2 seeds, 1,500 updates. Tests on 200 held-out sessions.

## Results (`results/summary.md`, `results/reach_success.png`)
**Memory makes the arm learn from its own reaches.** On E-Z sessions (75 training sessions, E-Z trained):
reach success 50% with memory vs 12% without; it climbs with each revisit to a toy within the session:
10% (1st), 19% (2nd), 29% (3rd), 46% (6th), 73% (10th and later). Without memory it stays at ~12%.

**On the MuJoCo arm** (20 held-out sessions, closed loop, touch at any step): touched 63% with memory vs
29% without, steps to touch 51 vs 77 (perfect knowledge: 100%, 23 steps); 10th+ visit 81% vs 30%.

**E-Z experience trains a better memory, faster.** Tested on E-Z sessions: E-Z-trained 28% / 33% / 36% /
50% after 3 / 10 / 30 / 75 training sessions; random-trained 14% / 19% / 23% / 37%. On random test
sessions the advantage disappears (19% vs 22% at 75). On the arm, the E-Z vs random-trained difference
is small (63% vs 60%, 2 seeds), so this needs more seeds.

**Valleys: frequent toys sit in deeper basins of the reach embedding after E-Z experience.** Correlation
between basin depth and toy frequency: 0.80 (E-Z) vs 0.21 (random) in the view embedding, 0.68 vs 0.27
in the embedding the memory is read through.

**Costs.** Memory slightly hurts first visits (10% vs 12%, false matches to other toys) and naming the
toy (51% vs 60%), since the shared embedding now also serves recall. Runs were still improving at 1,500
updates.

## Guesses (please check)
1. 2 cm vision noise and "a touch reveals the true position".
2. During training, a reach counts as touched if the belief is within 1 cm (the motor policy is ~100%
   accurate there); the arm test uses the real simulator.
3. Toy layout changes every session, so toy positions can only be learned within a session. A fixed
   playroom would let positions of core toys be learned across sessions too.
4. Synthetic views as in phase4.

## Files
`reach_memory.py` (data, model, own-outcome unroll), `train_reach.py` (one run + tests),
`arm_reach_test.py` (MuJoCo closed loop), `analyze_reach.py`. `results/runs/` has JSON, weights, and
embeddings for the 75-session runs.

    python train_reach.py --cond ez --n_sessions 75 --seed 0 --memory on --out runs   # ~20 min, 1 thread
    python arm_reach_test.py --runs runs --n_sessions 20
    python analyze_reach.py --runs runs --out results
