"""Reference joint poses and a simple tripod gait for the hexapod."""

from __future__ import annotations

import math

import numpy as np

from crx_hexapod.env import LEG_NAMES, N_ACTUATORS

# Foot-down stand (matches MJCF keyframe "stand").
STAND_JOINTS = np.array([0.0, 0.25, 1.8, 1.57, 0.0, 0.0], dtype=np.float64)
# Robust crouch: lower than stand, holds on the feet under small joint noise.
CROUCH_JOINTS = np.array([0.0, 0.90, 1.90, 1.57, 0.0, 0.0], dtype=np.float64)

STAND_HEIGHT = 1.32
CROUCH_HEIGHT = 1.15  # spawn; settles near 1.05 m
STAND_SETTLED_Z = 1.30
CROUCH_SETTLED_Z = 1.05

# Tripod groups in LEG_NAMES order: fl, fr, bl, br, ml, mr
TRIPOD_A = (0, 3, 4)  # fl, br, ml
TRIPOD_B = (1, 2, 5)  # fr, bl, mr

# J1 stride sign so +phase pushes the stance foot backward / swing forward.
# Derived from mount yaw (left +, right -) and verified by a short gait probe.
J1_SIGN = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)


def tile_pose(joints6: np.ndarray) -> np.ndarray:
    return np.tile(np.asarray(joints6, dtype=np.float64), len(LEG_NAMES))


STAND_CTRL = tile_pose(STAND_JOINTS)
CROUCH_CTRL = tile_pose(CROUCH_JOINTS)

# Platform-frame mount Y, used by the roll catch.
_MOUNT_Y = np.array([0.245, -0.245, 0.245, -0.245, 0.245, -0.245], dtype=np.float64)


def lock_wrists(ctrl: np.ndarray) -> np.ndarray:
    out = np.asarray(ctrl, dtype=np.float64).copy()
    for i in range(len(LEG_NAMES)):
        out[i * 6 + 3] = STAND_JOINTS[3]
        out[i * 6 + 4] = 0.0
        out[i * 6 + 5] = 0.0
    return out


def recover_catch_ctrl(roll: float, gain: float | None = None) -> np.ndarray:
    """Crouch with wrists locked foot-down, lengthening the downhill side."""
    if gain is None:
        gain = 2.8 if abs(float(roll)) > 0.28 else 1.8
    ctrl = CROUCH_CTRL.copy()
    for i, my in enumerate(_MOUNT_Y):
        adj = gain * float(roll) * float(np.sign(my))
        ctrl[i * 6 + 1] = float(np.clip(CROUCH_JOINTS[1] + adj, 0.2, 1.4))
        ctrl[i * 6 + 2] = float(np.clip(CROUCH_JOINTS[2] - 0.3 * adj, 1.4, 2.6))
    return lock_wrists(ctrl)


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def standup_ctrl(progress: float) -> np.ndarray:
    a = smoothstep(progress)
    return (1.0 - a) * CROUCH_CTRL + a * STAND_CTRL


def walk_ctrl(
    phase: float,
    cmd_vx: float,
    *,
    lift: float = 0.20,
    stride: float = 0.40,
) -> np.ndarray:
    """Tripod gait around the stand pose. phase is radians.

    Forward progress comes mainly from J2 pitch on inverted CRX legs; J3 lifts
    the swing foot. J1 sign alone barely translated the platform in probes.
    """
    speed_scale = float(np.clip(abs(cmd_vx) / 0.25, 0.4, 1.8))
    direction = 1.0 if cmd_vx >= 0.0 else -1.0
    ctrl = STAND_CTRL.copy()
    for i in range(len(LEG_NAMES)):
        local = phase if i in TRIPOD_A else phase + math.pi
        s = math.sin(local)
        swing = max(0.0, s)
        ctrl[i * 6 + 2] = STAND_JOINTS[2] + lift * swing
        ctrl[i * 6 + 1] = STAND_JOINTS[1] + direction * stride * speed_scale * s - 0.06 * swing
    return ctrl


def wrap_phase(phase: float) -> float:
    return float(phase % (2.0 * math.pi))
