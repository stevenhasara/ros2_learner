"""Gymnasium environment: six inverted Fanuc CRX-5iA legs under a free platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_MODEL = ASSETS_DIR / "hexapod.xml"

LEG_NAMES = ("fl", "fr", "bl", "br", "ml", "mr")
JOINT_SUFFIXES = ("J1", "J2", "J3", "J4", "J5", "J6")
N_LEGS = 6
N_DOF_PER_LEG = 6
N_ACTUATORS = N_LEGS * N_DOF_PER_LEG  # 36

# Observation layout:
#   platform pos (3) + quat (4) + lin vel (3) + ang vel (3) = 13
#   joint qpos (36) + joint qvel (36) = 72
#   foot touch (6) = 6
# Total = 91
OBS_DIM = 13 + N_ACTUATORS + N_ACTUATORS + N_LEGS


class CrxHexapodEnv(gym.Env):
    """Free-floating chair-sized platform supported by 6 CRX-5iA arms as legs.

    Action (Box[-1, 1]^36): absolute joint position targets, normalized to each
    joint's MJCF range. Order is leg-major: fl_J1..fl_J6, fr_..., ..., mr_J6.

    Observation: platform pose/velocity, all joint angles/velocities, and a
    cheap foot-contact flag per leg (1 if that foot geom contacts the floor).
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 50}

    def __init__(
        self,
        model_path: str | Path | None = None,
        render_mode: str | None = None,
        frame_skip: int = 10,
        max_episode_steps: int = 1000,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)

        path = Path(model_path) if model_path else DEFAULT_MODEL
        if not path.is_file():
            raise FileNotFoundError(f"MJCF not found: {path}")

        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)

        self._joint_ids = [
            self.model.joint(f"{leg}_{js}").id
            for leg in LEG_NAMES
            for js in JOINT_SUFFIXES
        ]
        self._actuator_ids = [
            self.model.actuator(f"{leg}_{js}").id
            for leg in LEG_NAMES
            for js in JOINT_SUFFIXES
        ]
        self._qpos_addrs = [self.model.jnt_qposadr[j] for j in self._joint_ids]
        self._qvel_addrs = [self.model.jnt_dofadr[j] for j in self._joint_ids]

        # Joint limits for denormalizing actions.
        self._jnt_range = np.array(
            [self.model.jnt_range[j] for j in self._joint_ids], dtype=np.float64
        )

        self._platform_body = self.model.body("platform").id
        self._floor_geom = self.model.geom("floor").id
        self._foot_geom_ids = [
            self.model.geom(f"{leg}_foot_sphere").id for leg in LEG_NAMES
        ]

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_ACTUATORS,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None

        # Apply stand keyframe defaults.
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            mujoco.mj_forward(self.model, self.data)

    def _action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        lo = self._jnt_range[:, 0]
        hi = self._jnt_range[:, 1]
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        return mid + a * half

    def _foot_contacts(self) -> np.ndarray:
        flags = np.zeros(N_LEGS, dtype=np.float64)
        foot_set = {gid: i for i, gid in enumerate(self._foot_geom_ids)}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for g in (c.geom1, c.geom2):
                if g in foot_set and (
                    c.geom1 == self._floor_geom or c.geom2 == self._floor_geom
                ):
                    flags[foot_set[g]] = 1.0
        return flags

    def _get_obs(self) -> np.ndarray:
        # Freejoint is first: qpos[0:7], qvel[0:6]
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        linvel = self.data.qvel[0:3].copy()
        angvel = self.data.qvel[3:6].copy()

        jq = np.array([self.data.qpos[a] for a in self._qpos_addrs], dtype=np.float64)
        jv = np.array([self.data.qvel[a] for a in self._qvel_addrs], dtype=np.float64)
        feet = self._foot_contacts()

        obs = np.concatenate([pos, quat, linvel, angvel, jq, jv, feet])
        return obs.astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Optional small joint noise for domain variety.
        noise = float(options.get("joint_noise", 0.02))
        if noise > 0 and self.np_random is not None:
            for addr, (lo, hi) in zip(self._qpos_addrs, self._jnt_range):
                q = self.data.qpos[addr] + self.np_random.uniform(-noise, noise)
                self.data.qpos[addr] = float(np.clip(q, lo, hi))

        # Match ctrl to current joint targets.
        for act_id, addr in zip(self._actuator_ids, self._qpos_addrs):
            self.data.ctrl[act_id] = self.data.qpos[addr]

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        obs = self._get_obs()
        info = {"foot_contacts": obs[-N_LEGS:].copy()}
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        ctrl = self._action_to_ctrl(action)
        for act_id, val in zip(self._actuator_ids, ctrl):
            self.data.ctrl[act_id] = val

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        obs = self._get_obs()

        # Dense reward: stay upright and near stand height; bonus for foot contact.
        z = float(self.data.qpos[2])
        quat = self.data.qpos[3:7]
        # World up aligned with body +Z: 1 - 2(qx^2 + qy^2) for uprightness proxy.
        upright = 1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2)
        height_err = abs(z - 0.70)
        feet = obs[-N_LEGS:]
        reward = float(upright - 0.5 * height_err + 0.05 * feet.sum())

        terminated = bool(z < 0.15 or not np.isfinite(obs).all())
        truncated = self._step_count >= self.max_episode_steps
        info = {
            "foot_contacts": feet.copy(),
            "platform_height": z,
            "upright": upright,
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode not in ("rgb_array", "human"):
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
