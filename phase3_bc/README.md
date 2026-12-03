# Phase 3: behavior cloning, E-Z vs random reach training

First version (2026-12-01). Pure numpy plus MuJoCo, no PyTorch needed. Nothing is pushed anywhere.

## Conditions
| Name | Which reach happens in each 2 s bin |
|---|---|
| `ez` | E-Z picks one of 32 toys (re-pick of the toy in hand = hold for the bin) |
| `random_toy` | Sieve: same toys, same S gate, uniformly random pick |
| `random_loc` | Same bins as `random_toy`, but each reach goes to a fresh uniformly random point |
| `*_mm` | Movement-matched: in each session, the random condition's bins are kept in order until its movement steps equal E-Z's for that session |

Each condition uses the same 75 child sessions (`ez_reach/data/session_settings.csv`; sessions replayed from `ez_reach/data/recorded_series.npz`), one toy layout per session (shared by `ez` and `random_toy`), with chained bins (each starts where the last ended). There are 5 data seeds.

## Training regime (identical for every policy)
- MLP 12 → 256 → 256 → 2 (ReLU). Inputs are scaled by fixed constants, the same for every condition.
- MSE on the oracle's action, Adam, learning rate 1e-3 with cosine decay, batch 256, **20,000 updates for every policy** regardless of dataset size.
- Data sizes: 3, 10, 30 and 75 sessions (the same random subset of children for every condition within a seed), with 5 seeds.
- `bal`: each batch is half movement steps and half hold steps (holds are about 78% of the data). Run at 10 and 75 sessions.

## Tests (fixed, identical for every policy, all held out)
- `single`: 500 reaches to new random locations from random start poses.
- `seq_ez` / `seq_random`: 10 held-out child sessions on toy layouts never used in training, with E-Z-style or random-style toy sequences of up to 60 bins. The policy chains its own reaches, so its errors carry over. "Moves only" leaves out hold bins.
- Success = within 1 cm at the end of the bin. Also final distance, steps to first touch, and success by ring of the workspace.

## Results
See `results/summary.md` and `results/learning_curves.png`. In short:
- With 30 or more sessions every condition is at 99.7 to 100%. The task is too easy for differences to show there.
- With little data, E-Z training is worse: 64% vs 86 to 92% at 3 sessions, and 96% vs 99.7 to 99.9% at 10 sessions (new locations). This holds against the movement-matched random sets too, so it is not just E-Z having fewer movement steps.
- Likely reason: E-Z reaches fewer distinct places. In a 10-session training set E-Z visits 125 distinct target positions, random toy 281, random location 1,287. For a learner without memory, repeated reaches to the same toy add little new information.
- Weighting movement steps did not change the picture.

## Files
- `gen_data.py`: oracle demonstrations (`python gen_data.py --seed 0 --out <dir>/seed0`, about 4 min per seed; the data is ~120 MB per seed and is not kept in project files).
- `bc.py`: MLP, Adam training, closed-loop tests, probe set.
- `run_experiment.py`: all 150 runs (`--data <dir> --out results`, about 60 min on 4 cores; finished runs are skipped on restart).
- `analyze.py`: writes `results/summary.md` and `results/learning_curves.png`.
- `probe_activations.py`: hidden-layer activations on a common probe set (32 toys of a held-out layout × 8 start poses, labels: toy, step, moving).
- `results/models/`: weights of all 150 policies (`MLP.load`). `results/activations/`: `probe.npz` plus h1/h2 activations for the 75-session seed-0 policies. Run `probe_activations.py --pattern "*"` for all policies.

## Guesses (please check)
1. Observation scaling constants (fixed, not learned from each dataset).
2. 20,000 updates and a 256-256 MLP. These are standard values but were not tuned.
3. Test sequences capped at 60 bins per session.
4. Toy layout changes every session. A fixed layout (same playroom for every child) would make "frequent vs rare toy" testable.
