"""Evaluate hexapod skills with a trained policy or the zero-residual prior."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from crx_hexapod.skill_env import CrxHexapodSkillEnv
from crx_hexapod.train import policy_path


def load_policy(task: str):
    path = policy_path(task)
    if not path.is_file():
        return None
    from stable_baselines3 import PPO

    return PPO.load(str(path), device="cpu")


def run_episode(env: CrxHexapodSkillEnv, model, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    done = False
    rew = 0.0
    zs, vxs, feet, ups, nfs = [], [], [], [], []
    steps = 0
    while not done:
        if model is None:
            action = env.zero_residual()
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        rew += float(r)
        zs.append(info["platform_height"])
        vxs.append(info["vx"])
        feet.append(float(np.sum(info["foot_contacts"])))
        ups.append(info["upright"])
        nfs.append(info["n_nonfoot_floor"])
        steps += 1
        done = bool(term or trunc)
    return {
        "steps": steps,
        "return": rew,
        "z_end": zs[-1],
        "z_mean": float(np.mean(zs)),
        "vx_mean": float(np.mean(vxs)),
        "feet_end": feet[-1],
        "upright_end": ups[-1],
        "nf_max": float(np.max(nfs)),
        "fell": bool(info.get("upright", 1) < 0.5 or zs[-1] < 0.55),
    }


def success(task: str, ep: dict) -> bool:
    if task == "crouch":
        return ep["z_end"] < 1.08 and ep["z_end"] > 0.70 and ep["feet_end"] >= 4 and ep["upright_end"] > 0.85 and ep["nf_max"] == 0
    if task == "standup":
        return ep["z_end"] > 1.18 and ep["feet_end"] >= 4 and ep["upright_end"] > 0.85
    if task == "stand":
        return ep["z_end"] > 1.18 and ep["feet_end"] >= 4 and ep["upright_end"] > 0.9
    if task == "recover":
        return ep["z_end"] > 1.12 and ep["feet_end"] >= 4 and ep["upright_end"] > 0.85
    if task == "walk":
        return (not ep["fell"]) and ep["vx_mean"] > 0.05 and ep["upright_end"] > 0.7
    return False


def evaluate(task: str, episodes: int = 8, use_policy: bool = True, cmd_vx: float = 0.30) -> dict:
    model = load_policy(task) if use_policy else None
    env = CrxHexapodSkillEnv(task=task, cmd_vx=cmd_vx, max_episode_steps=300)
    rows = [run_episode(env, model, seed=i) for i in range(episodes)]
    env.close()
    succ = [success(task, r) for r in rows]
    summary = {
        "task": task,
        "policy": bool(model is not None),
        "episodes": episodes,
        "success_rate": float(np.mean(succ)),
        "vx_mean": float(np.mean([r["vx_mean"] for r in rows])),
        "z_end_mean": float(np.mean([r["z_end"] for r in rows])),
        "return_mean": float(np.mean([r["return"] for r in rows])),
    }
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="all")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--prior", action="store_true", help="evaluate zero-residual prior only")
    p.add_argument("--cmd-vx", type=float, default=0.30)
    args = p.parse_args()
    tasks = ["crouch", "standup", "recover", "walk"] if args.task == "all" else [args.task]
    for task in tasks:
        s = evaluate(task, episodes=args.episodes, use_policy=not args.prior, cmd_vx=args.cmd_vx)
        print(
            f"{s['task']}: policy={s['policy']} success={s['success_rate']:.2f} "
            f"vx={s['vx_mean']:.3f} z_end={s['z_end_mean']:.3f} return={s['return_mean']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
