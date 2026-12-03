# demo_html

Two self-contained pages (open directly in a browser, or serve with GitHub Pages):

- `architecture.html`: the pipeline as a live loop (E-Z play generator running in the browser, arm reach, memory store, real embedding map), each stage's results, caveats, code map.
- `reach_learning.html`: replay of one real held-out E-Z session (93 reaches) on the MuJoCo arm, memory on vs off, from recorded joint angles; plus the 20-session results by visit and the E-Z vs random training curve.
- `make_replay_trace.py`: records the replay (phase5 `ez_n75_s1_memon/memoff`, E-Z test session 3 of `arm_reach_test.py`'s 20). Needs torch and mujoco.
- `x_post.md`: draft X post and thread.

The E-Z model's equations and code are not in these pages: the architecture page replays recorded E-Z sequences. The model is under review; the pages invite readers to ask the author for the code by email (no address shown).

Numbers come from `phase5_reach_memory/results/summary.md`, `phase3_bc/results/summary.md`, and the E-Z play statistics (not in the public repo). The basin scatter is seed 0 of the 75-session memory runs (rho 0.84 vs 0.27; 2-seed mean 0.80 vs 0.21).
