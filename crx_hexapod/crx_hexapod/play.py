"""Run a saved skill policy or the zero-residual reference controller."""

from __future__ import annotations

import argparse
import os

import numpy as np

from crx_hexapod.eval_skills import load_policy
from crx_hexapod.skill_env import TASKS, CrxHexapodSkillEnv


def main() -> int:
    p = argparse.ArgumentParser(description="Play a hexapod skill")
    p.add_argument("--task", choices=TASKS, default="crouch")
    p.add_argument("--prior", action="store_true", help="ignore the policy; use the reference controller")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--cmd-vx", type=float, default=0.28)
    p.add_argument("--recover-tilt-deg", type=float, default=35.0)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    if args.render:
        os.environ.setdefault("MUJOCO_GL", "osmesa")

    model = None if args.prior else load_policy(args.task)
    env = CrxHexapodSkillEnv(
        task=args.task,
        cmd_vx=args.cmd_vx,
        recover_tilt_deg=args.recover_tilt_deg,
        render_mode="rgb_array" if args.render else None,
        max_episode_steps=args.steps,
    )
    obs, info = env.reset(seed=0)
    last = info
    vxs = []
    for _ in range(args.steps):
        if model is None:
            action = env.zero_residual()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, last = env.step(action)
        vxs.append(last["vx"])
        if term or trunc:
            break
    print(
        f"task={args.task} controller={'prior' if model is None else 'policy'} "
        f"z={last['platform_height']:.3f} upright={last['upright']:.3f} "
        f"feet={float(np.sum(last['foot_contacts'])):.0f} vx_mean={float(np.mean(vxs)):.3f}"
    )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
