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

    for t in range(200):
        # Bias toward stand keyframe targets (near 0 after normalization around mid-range
        # is wrong for asymmetric J3). Use small noise around zero action = mid-range.
        # Better: hold stand pose ctrl with light noise.
        # Hold near stand (zero) joint targets with light noise for the first
        # stretch, then small random actions.
        if t < 80:
            stand = np.zeros(36, dtype=np.float64)
            lo = env._jnt_range[:, 0]
            hi = env._jnt_range[:, 1]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            action = ((stand - mid) / np.maximum(half, 1e-6)).astype(np.float32)
            action = action + env.np_random.uniform(-0.03, 0.03, size=action.shape).astype(
                np.float32
            )
        else:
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

    # Render one frame headless.
    frame = env.render()
    env.close()

    print(f"steps=200 nan_steps={nan_steps} max_feet_in_contact={max_feet}")
    print(f"platform_z range=[{min_z:.3f}, {max_z:.3f}]")
    print(f"render frame shape={None if frame is None else frame.shape}")

    ok = nan_steps == 0 and max_feet >= 1 and frame is not None and np.isfinite(frame).all()
    if ok:
        print("SMOKE OK")
        return 0
    print(
        f"SMOKE FAIL nan_steps={nan_steps} max_feet={max_feet} frame={frame is not None}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
