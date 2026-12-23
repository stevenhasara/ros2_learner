"""Reference joint poses and a simple tripod gait for the hexapod."""

from __future__ import annotations

import math

import numpy as np

from crx_hexapod.env import LEG_NAMES, N_ACTUATORS

# Outward foot-down stand (matches MJCF keyframe "stand").
# J1 = 0 is the outward shoulder: each mount is yawed so the arm points away
# from the platform center. J2/J3 splay the elbows and feet outside the mounts.
# J3 is the elbow; this pose holds it near 125°, below the 170° penalty.
STAND_JOINTS = np.array([0.0, 0.55, 2.1, 1.57, 0.0, 0.0], dtype=np.float64)
# Crouch: lower than stand, J1 still outward, holds on the feet under the heavier deck.
CROUCH_JOINTS = np.array([0.0, 0.80, 2.15, 1.57, 0.0, 0.0], dtype=np.float64)

STAND_HEIGHT = 1.28
CROUCH_HEIGHT = 1.16  # spawn; settles near 1.12 m
STAND_SETTLED_Z = 1.24
CROUCH_SETTLED_Z = 1.12

# Shoulder / elbow limits used by the reward.
OUTWARD_SHOULDER = 0.0  # rad, J1
SHOULDER_BAND = math.radians(30.0)
ELBOW_LIMIT = math.radians(170.0)  # J3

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

# Platform-frame mount XY, used by the tip catch.
_MOUNT_X = np.array([0.395, 0.395, -0.395, -0.395, 0.0, 0.0], dtype=np.float64)
_MOUNT_Y = np.array([0.245, -0.245, 0.245, -0.245, 0.245, -0.245], dtype=np.float64)


def lock_wrists(ctrl: np.ndarray) -> np.ndarray:
    out = np.asarray(ctrl, dtype=np.float64).copy()
    for i in range(len(LEG_NAMES)):
        out[i * 6 + 3] = STAND_JOINTS[3]
        out[i * 6 + 4] = 0.0
        out[i * 6 + 5] = 0.0
    return out


def recover_catch_ctrl(roll: float, pitch: float = 0.0, gain: float | None = None) -> np.ndarray:
    """Crouch with wrists locked foot-down, lengthening the downhill legs."""
    tilt = max(abs(float(roll)), abs(float(pitch)))
    if gain is None:
        gain = 0.7 if tilt > 0.28 else 0.45
    # Keep the outward stand so the wrists do not fold onto the floor.
    ctrl = STAND_CTRL.copy()
    for i, (mx, my) in enumerate(zip(_MOUNT_X, _MOUNT_Y)):
        # Roll drops the +Y or -Y side. Pitch drops the +X or -X side.
        adj = gain * (float(roll) * float(np.sign(my)) - float(pitch) * float(np.sign(mx)))
        ctrl[i * 6 + 1] = float(np.clip(STAND_JOINTS[1] + adj, 0.30, 0.90))
        ctrl[i * 6 + 2] = float(np.clip(STAND_JOINTS[2] - 0.15 * adj, 1.90, 2.30))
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
    lift: float = 0.08,
    stride: float = 0.14,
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
