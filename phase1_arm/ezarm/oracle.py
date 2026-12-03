"""Scripted reach oracle (not learned). Used only to generate demonstrations.

Method: damped-least-squares inverse kinematics on the MuJoCo site Jacobian.
Each control step it moves the fingertip a bounded distance straight toward the
target (Cartesian straight-line reach), converts that to a joint step with
J^T (J J^T + lambda^2 I)^-1, and clips to the env's action limit.
Because it uses mj_jacSite it works for any arm, including a 7-DOF Franka later.

GUESS: straight-line Cartesian reaches with a speed cap. Human/infant reaches are
roughly straight with bell-shaped speed; this is a simple stand-in. Swap in a
minimum-jerk profile if trajectory shape matters for Phase 3.
"""
import mujoco
import numpy as np


class IKOracle:
    def __init__(self, env, max_cart_step=0.02, damping=0.02, gain=0.8):
        self.env, self.max_cart_step, self.damping, self.gain = env, max_cart_step, damping, gain
        self._jacp = np.zeros((3, env.model.nv))

    def act(self, obs=None):
        env = self.env
        err = env.target - env.fingertip
        n = np.linalg.norm(err)
        dx = self.gain * err
        if np.linalg.norm(dx) > self.max_cart_step:
            dx *= self.max_cart_step / np.linalg.norm(dx)
        mujoco.mj_jacSite(env.model, env.data, self._jacp, None, env.tip_id)
        J = self._jacp[:2]
        dq = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(2), dx)
        # Reference from the servo target, not measured q, so steps chain smoothly;
        # correct the lag between servo target and actual pose.
        dq += 0.5 * (env.data.qpos - env.data.ctrl)
        return np.clip(dq, -env.max_dq, env.max_dq).astype(np.float32)


def rollout(env, policy, seed=None, options=None, record=False):
    """Run one episode. Returns dict with transitions (obs, action, next_obs) and outcome."""
    obs, info = env.reset(seed=seed, options=options)
    traj = {"obs": [], "act": [], "next_obs": [], "frames": []}
    done = False
    while not done:
        a = policy.act(obs)
        nobs, r, term, trunc, info = env.step(a)
        traj["obs"].append(obs); traj["act"].append(a); traj["next_obs"].append(nobs)
        if record:
            traj["frames"].append(env.render())
        obs, done = nobs, term or trunc
    for k in ("obs", "act", "next_obs"):
        traj[k] = np.array(traj[k])
    traj.update(success=info["success"], final_distance=info["distance"], steps=env.t,
                reached_at=info["reached_at"],
                target=env.target)
    return traj
