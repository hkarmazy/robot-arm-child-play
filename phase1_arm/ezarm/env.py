"""Phase 1 environment: planar 2-DOF reacher in MuJoCo with a Gymnasium API.

Design choices (GUESSES, flagged for Hadar):
  * Action = change in joint position targets (radians per control step), clipped to
    +/- max_dq. Position servos track the targets. This keeps actions small, bounded
    and easy to clone, and it transfers to Franka (7 joints) unchanged.
  * Control step = 20 ms (10 physics steps of 2 ms); max_dq = 0.12 rad per step.
  * One child play bin (5 s) = one episode of 2 s arm time = 100 control steps (Hadar, 2026-12-01).
    The arm reaches, then holds on the toy for the rest of the bin. Success = fingertip within
    1 cm of the target at the END of the episode. Set end_on_success=True for the old
    stop-at-first-touch behaviour.
  * Workspace = annulus of radii [0.05, 0.20] m around the shoulder (arm reach is 0.22 m).
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

XML = Path(__file__).with_name("reacher2d.xml")


class Reacher2DEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, max_steps=100, max_dq=0.12, success_tol=0.01,
                 r_min=0.05, r_max=0.20, frame_skip=10, render_mode=None,
                 end_on_success=False):
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.max_steps, self.max_dq, self.success_tol = max_steps, max_dq, success_tol
        self.r_min, self.r_max, self.frame_skip = r_min, r_max, frame_skip
        self.render_mode = render_mode
        self.end_on_success = end_on_success
        self._renderer = None
        self.nq = self.model.nq
        self.tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fingertip")
        self.action_space = gym.spaces.Box(-max_dq, max_dq, (self.nq,), np.float32)
        # obs = cos q, sin q, qdot, fingertip xy, target xy, (target - fingertip) xy
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3 * self.nq + 6,), np.float64)
        self.elbow_range = self.model.jnt_range[1].copy()

    # ---------- workspace helpers ----------
    def sample_target(self, rng=None):
        """Uniform over the annulus area (the Phase 2 'uniform' regime)."""
        rng = rng or self.np_random
        r = np.sqrt(rng.uniform(self.r_min ** 2, self.r_max ** 2))
        th = rng.uniform(-np.pi, np.pi)
        return np.array([r * np.cos(th), r * np.sin(th)])

    def set_target(self, xy):
        self.data.mocap_pos[0, :2] = xy
        mujoco.mj_forward(self.model, self.data)

    @property
    def target(self):
        return self.data.mocap_pos[0, :2].copy()

    @property
    def fingertip(self):
        return self.data.site_xpos[self.tip_id, :2].copy()

    def _obs(self):
        q, qd = self.data.qpos.copy(), self.data.qvel.copy()
        tip, tgt = self.fingertip, self.target
        return np.concatenate([np.cos(q), np.sin(q), qd, tip, tgt, tgt - tip])

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        q0 = options.get("qpos")
        if q0 is None:  # random start pose
            q0 = np.array([self.np_random.uniform(-np.pi, np.pi),
                           self.np_random.uniform(*(0.9 * self.elbow_range))])
        self.data.qpos[:] = q0
        self.data.ctrl[:] = q0
        tgt = options.get("target")
        self.set_target(self.sample_target() if tgt is None else np.asarray(tgt, float))
        self.t = 0
        self.reached_at = None
        self._info()
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, float), -self.max_dq, self.max_dq)
        ctrl = self.data.ctrl + a
        ctrl[1] = np.clip(ctrl[1], *self.elbow_range)
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.t += 1
        info = self._info()
        reward = -info["distance"]
        terminated = bool(info["success"]) and self.end_on_success
        truncated = self.t >= self.max_steps
        return self._obs(), reward, terminated, truncated, info

    def _info(self):
        d = float(np.linalg.norm(self.target - self.fingertip))
        if d < self.success_tol and getattr(self, "reached_at", None) is None:
            self.reached_at = self.t
        return {"distance": d, "success": d < self.success_tol, "reached_at": self.reached_at}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 320, 320)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0, 0, 0]
            self._cam.distance, self._cam.elevation, self._cam.azimuth = 0.65, -90, 90
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
