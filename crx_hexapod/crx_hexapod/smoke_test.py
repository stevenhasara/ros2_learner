"""Headless smoke test: load model, random actions, check finite state + foot contact."""

from __future__ import annotations

import os
import sys

# Prefer OSMesa for CI / cloud headless (must be set before importing mujoco renderer).
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np


def main() -> int:
    from crx_hexapod.env import CrxHexapodEnv

    env = CrxHexapodEnv(render_mode="rgb_array")
    obs, info = env.reset(seed=0)
    print(f"obs shape={obs.shape} action_space={env.action_space.shape}")
    print(f"reset foot_contacts={info['foot_contacts']}")

    if not np.isfinite(obs).all():
        print("FAIL: non-finite observation on reset", file=sys.stderr)
        return 1

    nan_steps = 0
    max_feet = 0
    min_z = float("inf")
    max_z = float("-inf")
    max_nf = 0.0
    stand_action = env.stand_action()

    # Hold the stand pose so the platform settles onto the six rubber feet.
    settle_info = info
    force_samples = []
    for t in range(80):
        action = stand_action + env.np_random.uniform(-0.02, 0.02, size=stand_action.shape).astype(
            np.float32
        )
        obs, reward, terminated, truncated, settle_info = env.step(action)
        if not np.isfinite(obs).all() or not np.isfinite(reward):
            nan_steps += 1
        z = float(settle_info["platform_height"])
        min_z = min(min_z, z)
        max_z = max(max_z, z)
        max_feet = max(max_feet, int(settle_info["foot_contacts"].sum()))
        max_nf = max(max_nf, float(settle_info["n_nonfoot_floor"]))
        if t >= 40:
            force_samples.append(np.asarray(settle_info["foot_forces"], dtype=np.float64))

    mean_forces = np.mean(force_samples, axis=0) if force_samples else np.zeros(6)
    print(
        "mean foot force N: "
        + ", ".join(
            f"{name}={force:.1f}"
            for name, force in zip(("fl", "fr", "bl", "br", "ml", "mr"), mean_forces)
        )
    )
    print(
        "mean shoulder J1={:.3f} rad, max J3={:.1f} deg".format(
            float(settle_info.get("mean_shoulder", 0.0)),
            float(np.rad2deg(settle_info.get("max_j3", 0.0))),
        )
    )

    print(
        "settle feet={:.0f} z={:.3f} n_nonfoot_floor={} n_leg_leg={} n_robot_platform={}".format(
            float(settle_info["foot_contacts"].sum()),
            float(settle_info["platform_height"]),
            settle_info["n_nonfoot_floor"],
            settle_info["n_leg_leg"],
            settle_info["n_robot_platform"],
        )
    )

    for t in range(120):
        action = env.action_space.sample() * 0.2
        obs, reward, terminated, truncated, info = env.step(action)
        if not np.isfinite(obs).all() or not np.isfinite(reward):
            nan_steps += 1
        z = float(info["platform_height"])
        min_z = min(min_z, z)
        max_z = max(max_z, z)
        max_feet = max(max_feet, int(info["foot_contacts"].sum()))
        if terminated or truncated:
            obs, info = env.reset()

    frame = env.render()
    env.close()

    print(f"steps=200 nan_steps={nan_steps} max_feet_in_contact={max_feet}")
    print(f"platform_z range=[{min_z:.3f}, {max_z:.3f}]")
    print(f"render frame shape={None if frame is None else frame.shape}")

    middle_loaded = bool(mean_forces[4] > 50.0 and mean_forces[5] > 50.0)
    settle_ok = (
        float(settle_info["foot_contacts"].sum()) >= 6
        and float(settle_info["n_nonfoot_floor"]) == 0
        and float(settle_info["platform_height"]) > 0.9
        and middle_loaded
        and float(np.min(mean_forces)) > 50.0
    )
    ok = (
        nan_steps == 0
        and max_feet >= 6
        and settle_ok
        and frame is not None
        and np.isfinite(frame).all()
    )
    if ok:
        print("SMOKE OK")
        return 0
    print(
        f"SMOKE FAIL nan_steps={nan_steps} max_feet={max_feet} "
        f"settle_ok={settle_ok} max_nf_during_hold={max_nf} frame={frame is not None}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
