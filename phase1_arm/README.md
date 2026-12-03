# Phase 1: simulated arm + reach oracle

First version of Phase 1 from `ICDL_Robotics_Replication_Plan.pdf`.

## What is here
| File | What it does |
|---|---|
| `ezarm/reacher2d.xml` | MuJoCo model: planar 2-link arm (0.12 m + 0.10 m), position servos, a movable target |
| `ezarm/env.py` | `Reacher2DEnv`, a Gymnasium env. `reset(options={"target": (x, y)})` sets any target; omit it for a uniform random one |
| `ezarm/oracle.py` | `IKOracle` (scripted damped-least-squares IK, not learned) and `rollout()` which returns `(obs, act, next_obs)` arrays per episode |
| `eval_oracle.py` | Runs the oracle on N random start poses and targets, prints success rate by workspace radius |
| `viz.py` | Draws `oracle_reaches.gif` and `oracle_paths.png` (top-down, no OpenGL needed) |

## Run
```bash
pip install -r requirements.txt
python eval_oracle.py --n 10000
python viz.py
```

## Result (10,000 random reaches)
Success 99.94% (fingertip within 1 cm inside 2 s). Median 28 control steps (0.56 s), 95th percentile 58.
The 6 misses were slow reaches that passed near the arm's straight-elbow singularity; all finish given more time.

## Interface for Phase 2
```python
from ezarm import Reacher2DEnv, IKOracle, rollout
env = Reacher2DEnv(); oracle = IKOracle(env)
traj = rollout(env, oracle, seed=0, options={"target": (0.12, 0.05)})
traj["obs"], traj["act"], traj["next_obs"], traj["success"]
```
A Phase 2 sampler only needs to choose the sequence of `target`s (Zipf, clustered, mixed, E-Z driven).
Pass `options={"qpos": previous_final_qpos, ...}` to chain reaches so each reach starts where the last ended.

## Guesses (please check)
1. **Action = joint-position change per step** (max 0.12 rad), tracked by position servos. Torque control is the other option; this one is easier to clone and transfers to a Franka as is.
2. **Success = within 1 cm**, episode limit 100 steps of 20 ms, episode ends on first touch (the arm doesn't have to hold still).
3. **Workspace = annulus 5 to 20 cm** around the shoulder, flat table, no gravity, no objects yet (reach only, no grasp).
4. **Oracle reaches are roughly straight in hand space** at a capped speed. Not a minimum-jerk or infant-like speed profile.
5. **Observation** = cos/sin of joint angles, joint velocities, fingertip xy, target xy, target minus fingertip (12 numbers).
6. **Start pose** is random every episode by default.

## Not done yet
Franka Panda version, grasping, and on-screen rendering (this container has no OpenGL; `env.render()` works on a laptop).

## Toys (added 2026-12-01)
`toy_layout(n=32, seed=0)` returns 32 fixed toy positions in the workspace, at least 3 cm apart.
Each E-Z event "reach for toy k" becomes `rollout(..., options={"target": toys[k], "qpos": prev_qpos})`.
A repeat reach to the toy already in hand keeps the object: the hand is already on target, so the arm holds for the whole bin.

## Bin timing (Hadar, 2026-12-01)
One child bin (5 s) = one episode of 2 s arm time = 100 control steps. Episodes no longer stop at first touch: the arm reaches, then holds on the toy until the bin ends. `success` means within 1 cm at the end of the bin; `traj["reached_at"]` is the step of first touch. Use `Reacher2DEnv(end_on_success=True)` for the old behaviour.
Check on 5,000 random bins: 99.92% end on target, median first touch at step 28, the hand never drifts past 1 cm once it arrives. 500 chained toy bins: 100%.
Note for Phase 3: about 70% of each bin is holding (near-zero actions), so cloned policies will see far more holds than moves.
