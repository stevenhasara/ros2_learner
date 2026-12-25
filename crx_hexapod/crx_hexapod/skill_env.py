"""Skill tasks on top of the hexapod: crouch, stand-up, recover, walk."""

from __future__ import annotations

import math
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from crx_hexapod.env import LEG_NAMES, N_ACTUATORS, N_LEGS, OBS_DIM, CrxHexapodEnv
from crx_hexapod.poses import (
    CROUCH_CTRL,
    CROUCH_HEIGHT,
    CROUCH_SETTLED_Z,
    STAND_CTRL,
    STAND_HEIGHT,
    STAND_SETTLED_Z,
    lock_wrists,
    recover_catch_ctrl,
    standup_ctrl,
    walk_ctrl,
    wrap_phase,
)

TASKS = ("crouch", "stand", "standup", "recover", "walk")
# Extra obs: task one-hot (5) + cmd_vx (1) + sin/cos phase (2) + skill progress (1)
SKILL_OBS_DIM = OBS_DIM + len(TASKS) + 1 + 2 + 1


class CrxHexapodSkillEnv(CrxHexapodEnv):
    """Residual joint control around a task reference pose / gait.

    Action [-1, 1]^36 is a residual added to the task reference, scaled by
    ``residual_scale`` radians, then clipped to joint limits.
    """

    def __init__(
        self,
        task: str = "crouch",
        cmd_vx: float = 0.25,
        residual_scale: float | None = None,
        recover_tilt_deg: float = 22.0,
        standup_duration_s: float = 2.4,
        walk_freq_hz: float = 0.8,
        **kwargs: Any,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
        kwargs.setdefault("max_episode_steps", 400)
        super().__init__(**kwargs)
        self.task = task
        self.cmd_vx = float(cmd_vx)
        if residual_scale is None:
            residual_scale = {
                "crouch": 0.18,
                "stand": 0.12,
                "standup": 0.18,
                "recover": 0.22,
                "walk": 0.10,
            }[task]
        self.residual_scale = float(residual_scale)
        self.recover_tilt_deg = float(recover_tilt_deg)
        self.standup_duration_s = float(standup_duration_s)
        self.walk_freq_hz = float(walk_freq_hz)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(SKILL_OBS_DIM,), dtype=np.float32
        )
        self._phase = 0.0
        self._ref_ctrl = STAND_CTRL.copy()
        self._skill_t = 0.0
        self._recover_mode = "catch"
        self._recover_stable = 0
        self._recover_up_t = 0.0

    def _task_onehot(self) -> np.ndarray:
        v = np.zeros(len(TASKS), dtype=np.float64)
        v[TASKS.index(self.task)] = 1.0
        return v

    def _progress(self) -> float:
        if self.task == "standup":
            return float(np.clip(self._skill_t / max(self.standup_duration_s, 1e-6), 0.0, 1.0))
        return 0.0

    def _skill_obs(self, base: np.ndarray) -> np.ndarray:
        extra = np.concatenate(
            [
                self._task_onehot(),
                np.array([self.cmd_vx], dtype=np.float64),
                np.array([math.sin(self._phase), math.cos(self._phase)], dtype=np.float64),
                np.array([self._progress()], dtype=np.float64),
            ]
        )
        return np.concatenate([base.astype(np.float64), extra]).astype(np.float32)

    def _ctrl_to_action(self, ctrl: np.ndarray) -> np.ndarray:
        lo = self._jnt_range[:, 0]
        hi = self._jnt_range[:, 1]
        mid = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), 1e-6)
        return ((ctrl - mid) / half).astype(np.float32)

    def pose_action(self, ctrl: np.ndarray) -> np.ndarray:
        """Absolute-mode action (for the base env). Skill env uses residuals."""
        return self._ctrl_to_action(np.asarray(ctrl, dtype=np.float64))

    def zero_residual(self) -> np.ndarray:
        return np.zeros(N_ACTUATORS, dtype=np.float32)

    def _walk_reference(self) -> np.ndarray:
        """Tripod gait with roll, pitch, and height feedback so the deck stays level."""
        ctrl = walk_ctrl(self._phase, self.cmd_vx)
        z = float(self.data.qpos[2])
        roll = self._roll()
        pitch = self._pitch()
        # Smaller J2 reaches farther down on the inverted legs.
        height_adj = float(np.clip(0.8 * (1.235 - z), -0.03, 0.20))
        # Mount Y sign: fl, bl, ml are +Y. Mount X sign: front legs are +X.
        y_sign = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        x_sign = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0])
        for k in range(len(LEG_NAMES)):
            ctrl[k * 6 + 1] = float(
                np.clip(
                    ctrl[k * 6 + 1]
                    - height_adj
                    - 1.0 * roll * y_sign[k]
                    - 0.3 * pitch * x_sign[k],
                    0.12,
                    1.05,
                )
            )
        return lock_wrists(ctrl)

    def _reference_ctrl(self) -> np.ndarray:
        if self.task == "crouch":
            return CROUCH_CTRL.copy()
        if self.task == "stand":
            return STAND_CTRL.copy()
        if self.task == "standup":
            return standup_ctrl(self._progress())
        if self.task == "recover":
            if self._recover_mode == "catch":
                if self._upright() < 0.55:
                    return lock_wrists(STAND_CTRL.copy())
                return recover_catch_ctrl(self._roll(), self._pitch())
            if self._recover_mode == "standup":
                prog = self._recover_up_t / max(self.standup_duration_s, 1e-6)
                return lock_wrists(standup_ctrl(prog))
            return lock_wrists(STAND_CTRL.copy())
        if self.task == "walk":
            return self._walk_reference()
        return STAND_CTRL.copy()

    def _apply_residual(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        ref = self._reference_ctrl()
        self._ref_ctrl = ref
        ctrl = ref + a * self.residual_scale
        if self.task == "walk":
            # J5 and J6 stay at the stand values. The walk policy cannot move them.
            for i in range(len(LEG_NAMES)):
                ctrl[i * 6 + 4] = 0.0
                ctrl[i * 6 + 5] = 0.0
        lo = self._jnt_range[:, 0]
        hi = self._jnt_range[:, 1]
        return np.clip(ctrl, lo, hi)

    def _set_keyframe(self, name: str) -> None:
        kid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, name)
        if kid < 0:
            raise RuntimeError(f"missing keyframe {name}")
        mujoco.mj_resetDataKeyframe(self.model, self.data, kid)

    def _quat_from_rpy(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        # ZYX
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        q = np.array([w, x, y, z], dtype=np.float64)
        return q / np.linalg.norm(q)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        gym.Env.reset(self, seed=seed)
        options = options or {}
        self._phase = float(self.np_random.uniform(0.0, 2.0 * math.pi)) if self.task == "walk" else 0.0
        self._walk_x0 = 0.0
        self._walk_forward = 0.0
        self._rider_off_steps = 0
        self._skill_t = 0.0
        self._step_count = 0
        self._recover_mode = "catch"
        self._recover_stable = 0
        self._recover_up_t = 0.0

        if self.task == "crouch":
            self._set_keyframe("crouch")
        elif self.task == "standup":
            self._set_keyframe("crouch")
        elif self.task == "recover":
            # Start from a settled stand, then tip the free platform so the
            # robot must catch itself. The old drop-from-low-height reset put
            # the legs through the floor and made even tiny tilts unrecoverable.
            self._set_keyframe("stand")
            for act_id, val in zip(self._actuator_ids, STAND_CTRL):
                self.data.ctrl[act_id] = val
            mujoco.mj_forward(self.model, self.data)
            for _ in range(80):
                mujoco.mj_step(self.model, self.data)
            tilt = math.radians(float(options.get("tilt_deg", self.recover_tilt_deg)))
            tilt *= float(self.np_random.uniform(0.85, 1.10))
            axis = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            roll = tilt * math.cos(axis)
            pitch = tilt * math.sin(axis)
            yaw = float(self.np_random.uniform(-0.25, 0.25))
            q_before = self.data.qpos[3:7].copy()
            p_before = self.data.qpos[0:3].copy()
            q_after = self._quat_from_rpy(roll, pitch, yaw)
            self.data.qpos[3:7] = q_after
            self.data.qvel[3] = float(self.np_random.uniform(-0.25, 0.25))
            self.data.qvel[4] = float(self.np_random.uniform(-0.25, 0.25))
            # Put the rider on the tipped deck in the weld pose, leaning with the platform.
            self._place_rider_on_tipped_deck()
        else:
            self._set_keyframe("stand")

        if self.task != "recover":
            default_noise = 0.02 if self.task in ("crouch", "standup") else 0.0
            noise = float(options.get("joint_noise", default_noise))
            if noise > 0:
                for addr, (lo, hi) in zip(self._qpos_addrs, self._jnt_range):
                    q = self.data.qpos[addr] + self.np_random.uniform(-noise, noise)
                    self.data.qpos[addr] = float(np.clip(q, lo, hi))

        ref = self._reference_ctrl()
        for act_id, val in zip(self._actuator_ids, ref):
            self.data.ctrl[act_id] = val
        mujoco.mj_forward(self.model, self.data)

        # Let the tipped stand fall for a short moment before the policy acts.
        if self.task == "recover":
            for _ in range(8):
                mujoco.mj_step(self.model, self.data)

        self._walk_x0 = float(self.data.qpos[0])
        self._walk_forward = 0.0
        obs = self._skill_obs(self._get_obs())
        info = {
            "foot_contacts": self._foot_contacts(),
            "platform_height": float(self.data.qpos[2]),
            "forward": 0.0,
            "task": self.task,
            **self._undesired_contacts(),
        }
        return obs, info

    def _tip_rider_with_platform(
        self, p_before: np.ndarray, q_before: np.ndarray, q_after: np.ndarray
    ) -> None:
        """Keep the free rider standing on the deck when recovery tips the platform."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rider_free")
        if jid < 0:
            return
        adr = int(self.model.jnt_qposadr[jid])
        dof = int(self.model.jnt_dofadr[jid])
        # Rotation that takes the settled platform orientation to the tipped one.
        q_before_inv = np.array([q_before[0], -q_before[1], -q_before[2], -q_before[3]])
        delta = np.zeros(4)
        mujoco.mju_mulQuat(delta, q_after, q_before_inv)
        rel = self.data.qpos[adr : adr + 3] - p_before
        rotated = np.zeros(3)
        mujoco.mju_rotVecQuat(rotated, rel, delta)
        self.data.qpos[adr : adr + 3] = self.data.qpos[0:3] + rotated
        rider_quat = np.zeros(4)
        mujoco.mju_mulQuat(rider_quat, delta, self.data.qpos[adr + 3 : adr + 7])
        self.data.qpos[adr + 3 : adr + 7] = rider_quat
        self.data.qvel[dof : dof + 6] = 0.0

    def _rider_deck_state(self) -> dict[str, float]:
        """Rider lean and whether both shoes are still on the platform."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rider_free")
        if jid < 0:
            return {"upright": 1.0, "offset": 0.0, "contacts": 2.0, "on_deck": 1.0}
        adr = int(self.model.jnt_qposadr[jid])
        quat = self.data.qpos[adr + 3 : adr + 7]
        upright = float(1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2))
        offset = float(np.linalg.norm(self.data.qpos[adr : adr + 2] - self.data.qpos[0:2]))
        plat = self.model.geom("platform_plate").id
        feet = {
            self.model.geom("rider_foot_left").id,
            self.model.geom("rider_foot_right").id,
        }
        contacts = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & feet and plat in pair:
                contacts += 1
        on_deck = float(contacts > 0 and offset < 0.28 and self.data.qpos[adr + 2] > self.data.qpos[2])
        return {
            "upright": upright,
            "offset": offset,
            "contacts": float(contacts),
            "on_deck": on_deck,
        }

    def _rider_upright(self) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rider_free")
        if jid < 0:
            return 1.0
        adr = int(self.model.jnt_qposadr[jid])
        quat = self.data.qpos[adr + 3 : adr + 7]
        return float(1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2))

    def _place_rider_on_tipped_deck(self) -> None:
        """Seat the rider on the deck after a recovery tip, matching the soft weld."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "rider_free")
        if jid < 0:
            return
        adr = int(self.model.jnt_qposadr[jid])
        dof = int(self.model.jnt_dofadr[jid])
        offset = np.array([0.0, 0.0, 0.02], dtype=np.float64)
        rotated = np.zeros(3, dtype=np.float64)
        mujoco.mju_rotVecQuat(rotated, offset, self.data.qpos[3:7])
        self.data.qpos[adr : adr + 3] = self.data.qpos[0:3] + rotated
        self.data.qpos[adr + 3 : adr + 7] = self.data.qpos[3:7]
        self.data.qvel[dof : dof + 6] = 0.0

    def _roll(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        return float(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))

    def _pitch(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        sinp = 2.0 * (w * y - z * x)
        sinp = float(np.clip(sinp, -1.0, 1.0))
        return float(math.asin(sinp))

    def _update_recover_mode(self, dt: float) -> None:
        z = float(self.data.qpos[2])
        upright = self._upright()
        feet = float(self._foot_contacts().sum())
        if self._recover_mode == "catch":
            if z > 0.94 and upright > 0.97 and feet >= 5 and self._skill_t > 0.8:
                self._recover_stable += 1
            else:
                self._recover_stable = 0
            if self._recover_stable >= 10:
                self._recover_mode = "stand"
                self._recover_up_t = 0.0
        elif self._recover_mode == "stand":
            # If the stand command loses the catch, go back to leveling.
            if z < 0.95 or upright < 0.90 or feet < 4:
                self._recover_mode = "catch"
                self._recover_stable = 0
        elif self._recover_mode == "standup":
            self._recover_up_t += dt
            if self._recover_up_t >= self.standup_duration_s:
                self._recover_mode = "stand"

    def _upright(self) -> float:
        quat = self.data.qpos[3:7]
        return float(1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2))

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        ctrl = self._apply_residual(action)
        for act_id, val in zip(self._actuator_ids, ctrl):
            self.data.ctrl[act_id] = val

        dt = self.frame_skip * float(self.model.opt.timestep)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        self._skill_t += dt
        if self.task == "walk":
            self._phase = wrap_phase(self._phase + 2.0 * math.pi * self.walk_freq_hz * dt)
        if self.task == "recover":
            self._update_recover_mode(dt)

        base = self._get_obs()
        obs = self._skill_obs(base)
        z = float(self.data.qpos[2])
        upright = self._upright()
        feet = self._foot_contacts()
        contacts = self._undesired_contacts()
        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        penalty = (
            contacts["penalty_leg_leg"]
            + contacts["penalty_nonfoot_floor"]
            + contacts["penalty_robot_platform"]
        )
        posture = self.posture_terms()
        posture_term = (
            posture["reward_shoulder"]
            + posture["reward_load"]
            - posture["penalty_elbow"]
        )

        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        act_pen = 0.04 * float(np.mean(act * act))

        if self.task == "crouch":
            height_err = abs(z - CROUCH_SETTLED_Z)
            reward = upright - 1.2 * height_err + 0.06 * feet.sum() - penalty - act_pen
            reward += posture_term
            reward -= 0.05 * (vx * vx + vy * vy)
            terminated = bool(z < 0.45 or upright < 0.4 or not np.isfinite(obs).all())
        elif self.task == "stand":
            height_err = abs(z - STAND_SETTLED_Z)
            reward = upright - 1.0 * height_err + 0.05 * feet.sum() - penalty - act_pen
            reward += posture_term
            terminated = bool(z < 0.55 or upright < 0.4 or not np.isfinite(obs).all())
        elif self.task == "standup":
            target_z = (1.0 - self._progress()) * CROUCH_SETTLED_Z + self._progress() * STAND_SETTLED_Z
            height_err = abs(z - target_z)
            reward = upright - 1.0 * height_err + 0.05 * feet.sum() - penalty - act_pen
            reward += posture_term
            reward += 0.4 * np.clip((z - CROUCH_SETTLED_Z) / (STAND_SETTLED_Z - CROUCH_SETTLED_Z), 0, 1)
            terminated = bool(z < 0.40 or upright < 0.35 or not np.isfinite(obs).all())
        elif self.task == "recover":
            # Do not terminate on a fall; reward getting back to stand.
            height_term = np.clip(z / STAND_SETTLED_Z, 0.0, 1.2)
            reward = 1.4 * upright + 0.8 * height_term + 0.08 * feet.sum() - penalty
            reward += posture_term
            if upright > 0.9 and z > 1.15 and feet.sum() >= 4:
                reward += 0.6
            rider = self._rider_deck_state()
            reward += 0.8 * rider["upright"] + 0.5 * rider["on_deck"] - 1.5 * rider["offset"]
            terminated = bool(not np.isfinite(obs).all())
        else:  # walk
            height_err = abs(z - STAND_SETTLED_Z)
            rider = self._rider_deck_state()
            forward = float(self.data.qpos[0]) - self._walk_x0
            if rider["on_deck"] < 0.5:
                self._rider_off_steps += 1
            else:
                self._rider_off_steps = 0
            # A single contact flicker is not a fall. Count the rider off only
            # after the shoes stay off the deck, or the rider tips past 0.45.
            rider_down = rider["upright"] < 0.45 or self._rider_off_steps >= 8
            fallen = rider_down or z < 0.95 or upright < 0.55
            if self.rider:
                # 10 s walk: reward how far the platform moves, and punish a rider fall.
                reward = (
                    40.0 * (forward - self._walk_forward)
                    + 4.0 * float(np.clip(vx, -0.2, 0.6))
                    + 0.4 * upright
                    - 2.0 * (self._roll() ** 2 + self._pitch() ** 2)
                    - 1.4 * height_err
                    + 0.03 * feet.sum()
                    - penalty
                    + posture_term
                    + 0.4 * rider["upright"]
                )
                if rider_down:
                    reward -= 150.0
                elif z < 0.95 or upright < 0.55:
                    # A sink also ends the 10 s window, so it must not pay.
                    reward -= 80.0
            else:
                # Distance and forward speed have to beat a stand-still survival score.
                # Stance, elbow, and foot-load terms stay in posture_term.
                reward = (
                    30.0 * (forward - self._walk_forward)
                    + 8.0 * float(np.clip(vx, -0.2, 0.6))
                    + 0.4 * upright
                    - 2.0 * (self._roll() ** 2 + self._pitch() ** 2)
                    - 1.4 * height_err
                    + 0.03 * feet.sum()
                    - penalty
                    + posture_term
                    + 0.3 * rider["upright"]
                )
                if vx < 0.03:
                    reward -= 1.0
            self._walk_forward = forward
            terminated = bool(fallen or not np.isfinite(obs).all())

        truncated = self._step_count >= self.max_episode_steps
        if self.task == "walk" and self.rider and truncated and not terminated:
            # Extra credit for the distance covered in the 10 s window.
            reward += 30.0 * (float(self.data.qpos[0]) - self._walk_x0)
        info = {
            "foot_contacts": feet.copy(),
            "platform_height": z,
            "forward": float(self.data.qpos[0]) - getattr(self, "_walk_x0", 0.0),
            "upright": upright,
            "vx": vx,
            "vy": vy,
            "task": self.task,
            "cmd_vx": self.cmd_vx,
            "mean_shoulder": posture["mean_shoulder"],
            "max_j3": posture["max_j3"],
            "foot_forces": posture["foot_forces"].copy(),
            **contacts,
        }
        return obs, float(reward), terminated, truncated, info


def make_skill_env(task: str, **kwargs: Any) -> CrxHexapodSkillEnv:
    return CrxHexapodSkillEnv(task=task, **kwargs)
