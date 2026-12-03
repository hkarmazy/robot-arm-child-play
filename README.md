# Learning to reach from toddler-like play

A simulated robot arm that learns from its own reaches during play sessions shaped like children's toy play.
A memory model of how children choose toys (E-Z) decides what the arm reaches for. The arm stores what its
own reaches produced in a learned embedding memory, and uses that memory to reach better the next time it
meets the same toy.

**Demos:** `demo_html/architecture.html` (how the pieces fit) and `demo_html/reach_learning.html`
(replay of a held-out play session on the MuJoCo arm, memory on vs off). Open them in a browser.

## Main results (simulation)
- With memory the arm touches 63% of toys in 20 held-out play sessions, against 29% without (100% with perfect knowledge).
- Success climbs with each revisit to a toy within a session: 81% by the 10th visit, against 30% without memory.
- Memory trained on E-Z play learns faster: 28% after 3 training sessions and 50% after 75, against 14% and 37% when trained on random play (tested on E-Z sessions).
- Frequent toys sit in deeper basins of the learned embedding after E-Z play (correlation 0.80 with frequency, against 0.21 after random play).

Caveats: vision is simulated (2 cm noise, synthetic toy views), a touch reveals the toy's exact position,
reaching only on a 2-joint planar arm, 2 seeds for the memory runs. On the arm itself E-Z vs random training
is close (63% vs 60%). Details and open guesses are in each folder's README.

## Repository
| Folder | What it holds |
|---|---|
| `phase1_arm/` | MuJoCo 2-link arm, toy layout, scripted IK oracle |
| `phase3_bc/` | Motor network trained by behaviour cloning on E-Z vs random reaches, results |
| `phase4_memory/` | ICDL embedding learner on the arm's play sessions, basin analysis |
| `phase5_reach_memory/` | The memory inside the reach loop, MuJoCo closed-loop test |
| `demo_html/` | The two demo pages and the script that records the replay |
| `ez_reach/` | Recorded E-Z play sessions and a replay stand-in for the E-Z code (see below) |

Trained models (`.pt`, `.npz`) and saved activations are included next to each phase's results, so the tables and plots can be recomputed without retraining.

## The E-Z model
The E-Z memory model is under review for publication, so its equations and code are not included here.
Instead, `ez_reach/` replays the play sessions the real model produced, for every session the scripts here use,
so all results can be rerun (checked: identical sessions). New sessions need the model itself: if you would like
the memory model code for research, please reach out by email.

## Install and rerun
    pip install -r requirements.txt
    cd phase5_reach_memory && python arm_reach_test.py --runs results/runs --n_sessions 20   # MuJoCo test of the saved memories
Each folder's README lists its commands (training, tests, analysis). Phase 3 demonstrations are regenerated with
`phase3_bc/gen_data.py` (about 4 min per seed), as they are too large to store.
