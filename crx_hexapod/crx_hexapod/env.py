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
NORIDER_MODEL = ASSETS_DIR / "hexapod_norider.xml"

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
        rider: bool = True,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.rider = bool(rider)

        if model_path:
            path = Path(model_path)
        else:
            path = DEFAULT_MODEL if self.rider else NORIDER_MODEL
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
        self._platform_geom = self.model.geom("platform_plate").id
        self._floor_geom = self.model.geom("floor").id
        self._foot_geom_ids = [
            self.model.geom(f"{leg}_foot_sphere").id for leg in LEG_NAMES
        ]
        self._foot_post_ids = [
            self.model.geom(f"{leg}_foot_post").id for leg in LEG_NAMES
        ]
        self._j1_addrs = [
            self.model.jnt_qposadr[self.model.joint(f"{leg}_J1").id] for leg in LEG_NAMES
        ]
        self._j3_addrs = [
            self.model.jnt_qposadr[self.model.joint(f"{leg}_J3").id] for leg in LEG_NAMES
        ]
        self._build_contact_sets()
        self._stand_height = (
            float(self.model.key_qpos[0, 2]) if self.model.nkey > 0 else 1.30
        )
        self._stand_ctrl = (
            np.array(self.model.key_ctrl[0], dtype=np.float64)
            if self.model.nkey > 0
            else np.zeros(N_ACTUATORS, dtype=np.float64)
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_ACTUATORS,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None

        # Penalty weights (reward units per unique undesired contact pair).
        self.w_leg_leg = 0.5
        self.w_nonfoot_floor = 0.5
        self.w_robot_platform = 0.5
        # Outward shoulder is J1 = 0 after each mount yaw. Reward the mean J1
        # while it stays inside ±30°. J3 is the elbow; penalize angles above 170°.
        self.outward_shoulder = 0.0
        self.shoulder_band = float(np.deg2rad(30.0))
        self.elbow_limit = float(np.deg2rad(170.0))

        # Apply stand keyframe defaults.
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            mujoco.mj_forward(self.model, self.data)

    def _body_name(self, body_id: int) -> str:
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""

    def _leg_of_body(self, body_id: int) -> int | None:
        name = self._body_name(body_id)
        for i, leg in enumerate(LEG_NAMES):
            if name.startswith(f"{leg}_"):
                return i
        return None

    def _build_contact_sets(self) -> None:
        """Classify geoms for foot support vs undesired collisions."""
        self._foot_support_geoms: set[int] = set()
        self._base_geoms: set[int] = set()
        self._robot_geoms: set[int] = set()
        self._geom_leg: dict[int, int] = {}
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            bname = self._body_name(bid)
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            leg = self._leg_of_body(bid)
            if leg is None:
                continue
            self._robot_geoms.add(gid)
            self._geom_leg[gid] = leg
            if bname.endswith("_foot") or gname.endswith("_foot_sphere") or gname.endswith(
                "_foot_post"
            ):
                self._foot_support_geoms.add(gid)
            if bname.endswith("_base_link"):
                self._base_geoms.add(gid)

    def stand_action(self) -> np.ndarray:
        """Normalized action that holds the default stand joint targets."""
        lo = self._jnt_range[:, 0]
        hi = self._jnt_range[:, 1]
        mid = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), 1e-6)
        return ((self._stand_ctrl - mid) / half).astype(np.float32)

    def _action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        lo = self._jnt_range[:, 0]
        hi = self._jnt_range[:, 1]
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        return mid + a * half

    def foot_normal_forces(self) -> np.ndarray:
        """Normal contact force (N) on each foot sphere or post against the floor."""
        forces = np.zeros(N_LEGS, dtype=np.float64)
        sphere = {gid: i for i, gid in enumerate(self._foot_geom_ids)}
        post = {gid: i for i, gid in enumerate(self._foot_post_ids)}
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if self._floor_geom not in (g1, g2):
                continue
            other = g2 if g1 == self._floor_geom else g1
            leg = sphere.get(other, post.get(other))
            if leg is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            forces[leg] += abs(float(wrench[0]))
        return forces

    def posture_terms(self) -> dict[str, float]:
        """Shoulder-band reward, elbow penalty, and even six-foot load reward."""
        j1 = np.array([self.data.qpos[a] for a in self._j1_addrs], dtype=np.float64)
        j3 = np.array([self.data.qpos[a] for a in self._j3_addrs], dtype=np.float64)
        mean_shoulder = float(np.mean(j1))
        shoulder_err = abs(mean_shoulder - self.outward_shoulder)
        # Full reward inside the band; falls off outside it.
        if shoulder_err <= self.shoulder_band:
            reward_shoulder = 0.25
        else:
            reward_shoulder = 0.25 - 0.8 * (shoulder_err - self.shoulder_band)
        # Also keep each shoulder near the outward pose, so opposite errors cannot cancel.
        reward_shoulder -= 0.15 * float(np.mean(np.maximum(np.abs(j1 - self.outward_shoulder) - self.shoulder_band, 0.0)))

        elbow_excess = np.maximum(j3 - self.elbow_limit, 0.0)
        # About 0.14 reward per degree a joint sits above 170°.
        penalty_elbow = 8.0 * float(np.sum(elbow_excess))

        forces = self.foot_normal_forces()
        mean_force = float(np.mean(forces))
        if mean_force > 1.0:
            spread = float(np.std(forces) / mean_force)
            # Middle feet are indices 4 and 5 (ml, mr). They must carry load.
            mid = forces[4:6]
            mid_share = float(np.min(mid) / mean_force)
            reward_load = 0.30 * float(np.clip(1.0 - spread, 0.0, 1.0))
            reward_load += 0.15 * float(np.clip(mid_share, 0.0, 1.0))
            if float(np.min(forces)) < 0.25 * mean_force:
                reward_load -= 0.25
        else:
            spread = 1.0
            mid_share = 0.0
            reward_load = -0.20

        return {
            "mean_shoulder": mean_shoulder,
            "reward_shoulder": float(reward_shoulder),
            "max_j3": float(np.max(j3)),
            "penalty_elbow": float(penalty_elbow),
            "reward_load": float(reward_load),
            "foot_force_spread": float(spread),
            "middle_foot_share": float(mid_share),
            "foot_forces": forces,
        }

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

    def _undesired_contacts(self) -> dict[str, float]:
        """Count unique undesired contact pairs.

        Allowed support: foot sphere/post vs floor.
        Penalized:
          - geoms from two different legs
          - non-foot robot geom vs floor
          - robot geom vs platform, except base_link (welded mount)
        """
        leg_leg: set[tuple[int, int]] = set()
        nonfoot_floor: set[tuple[int, int]] = set()
        robot_platform: set[tuple[int, int]] = set()

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = (min(g1, g2), max(g1, g2))

            if self._floor_geom in (g1, g2):
                other = g2 if g1 == self._floor_geom else g1
                if other in self._robot_geoms and other not in self._foot_support_geoms:
                    nonfoot_floor.add(pair)
                continue

            if self._platform_geom in (g1, g2):
                other = g2 if g1 == self._platform_geom else g1
                if other in self._robot_geoms and other not in self._base_geoms:
                    robot_platform.add(pair)
                continue

            leg1 = self._geom_leg.get(g1)
            leg2 = self._geom_leg.get(g2)
            if leg1 is not None and leg2 is not None and leg1 != leg2:
                leg_leg.add(pair)

        n_ll = float(len(leg_leg))
        n_nf = float(len(nonfoot_floor))
        n_rp = float(len(robot_platform))
        return {
            "n_leg_leg": n_ll,
            "n_nonfoot_floor": n_nf,
            "n_robot_platform": n_rp,
            "penalty_leg_leg": self.w_leg_leg * n_ll,
            "penalty_nonfoot_floor": self.w_nonfoot_floor * n_nf,
            "penalty_robot_platform": self.w_robot_platform * n_rp,
        }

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
        contacts = self._undesired_contacts()
        info = {
            "foot_contacts": obs[-N_LEGS:].copy(),
            "platform_height": float(self.data.qpos[2]),
            **contacts,
        }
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
        height_err = abs(z - self._stand_height)
        feet = obs[-N_LEGS:]
        contacts = self._undesired_contacts()
        reward_upright = float(upright)
        reward_height = float(-0.5 * height_err)
        reward_feet = float(0.05 * feet.sum())
        penalty = (
            contacts["penalty_leg_leg"]
            + contacts["penalty_nonfoot_floor"]
            + contacts["penalty_robot_platform"]
        )
        posture = self.posture_terms()
        reward = float(
            reward_upright
            + reward_height
            + reward_feet
            + posture["reward_shoulder"]
            + posture["reward_load"]
            - posture["penalty_elbow"]
            - penalty
        )

        terminated = bool(z < 0.35 or not np.isfinite(obs).all())
        truncated = self._step_count >= self.max_episode_steps
        info = {
            "foot_contacts": feet.copy(),
            "platform_height": z,
            "upright": upright,
            "reward_upright": reward_upright,
            "reward_height": reward_height,
            "reward_feet": reward_feet,
            "mean_shoulder": posture["mean_shoulder"],
            "reward_shoulder": posture["reward_shoulder"],
            "max_j3": posture["max_j3"],
            "penalty_elbow": posture["penalty_elbow"],
            "reward_load": posture["reward_load"],
            "foot_forces": posture["foot_forces"].copy(),
            **contacts,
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
