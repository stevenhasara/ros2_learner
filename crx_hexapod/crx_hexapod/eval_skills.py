"""Evaluate hexapod skills with a trained policy or the zero-residual prior."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from crx_hexapod.skill_env import CrxHexapodSkillEnv
from crx_hexapod.train import policy_path


def load_policy(task: str, rider: bool = True):
    path = policy_path(task, rider=rider)
    if not path.is_file():
        return None
    from stable_baselines3 import PPO

    return PPO.load(str(path), device="cpu")


def run_episode(env: CrxHexapodSkillEnv, model, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    done = False
    rew = 0.0
    zs, vxs, feet, ups, nfs = [], [], [], [], []
    nf_end = 0.0
    rider_up_end = 1.0
    rider_on_deck = 1.0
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
        nf_end = float(info["n_nonfoot_floor"])
        rider_up_end = float(env._rider_upright()) if hasattr(env, "_rider_upright") else 1.0
        rider_on_deck = float(env._rider_deck_state()["on_deck"]) if hasattr(env, "_rider_deck_state") else 1.0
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
        "nf_end": nf_end,
        "rider_up_end": rider_up_end,
        "rider_on_deck": rider_on_deck,
        "fell": bool(info.get("upright", 1) < 0.5 or zs[-1] < 0.55),
    }


def success(task: str, ep: dict) -> bool:
    if task == "crouch":
        return ep["z_end"] < 1.20 and ep["z_end"] > 0.95 and ep["feet_end"] >= 5 and ep["upright_end"] > 0.9 and ep["nf_max"] == 0
    if task == "standup":
        return ep["z_end"] > 1.20 and ep["feet_end"] >= 5 and ep["upright_end"] > 0.9
    if task == "stand":
        return ep["z_end"] > 1.18 and ep["feet_end"] >= 4 and ep["upright_end"] > 0.9
    if task == "recover":
        # Score the recovered stand. Brief non-foot contact while catching a tip is allowed.
        return (
            ep["z_end"] > 1.22
            and ep["feet_end"] >= 6
            and ep["upright_end"] > 0.95
            and ep.get("nf_end", ep["nf_max"]) == 0
            and ep.get("rider_on_deck", 0.0) > 0.5
            and ep.get("rider_up_end", 0.0) > 0.7
        )
    if task == "walk":
        return (
            ep["steps"] >= 400
            and ep["z_end"] > 1.10
            and ep["feet_end"] >= 4
            and ep["vx_mean"] > 0.12
            and ep["upright_end"] > 0.75
            and ep.get("rider_up_end", 1.0) > 0.7
            and ep.get("rider_on_deck", 0.0) > 0.5
        )
    return False


def evaluate(
    task: str,
    episodes: int = 12,
    use_policy: bool = True,
    cmd_vx: float = 0.40,
    recover_tilt_deg: float = 25.0,
    rider: bool = True,
) -> dict:
    # The rider walk policy also runs with no rider, and it walked farther
    # than the no-rider retrain. Use it for the no-rider evaluation.
    model = load_policy(task, rider=True) if use_policy else None
    env = CrxHexapodSkillEnv(
        task=task,
        cmd_vx=cmd_vx,
        recover_tilt_deg=recover_tilt_deg,
        max_episode_steps=600 if task == "recover" else (900 if task == "walk" else 400),
        rider=rider,
    )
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
        "feet_end_mean": float(np.mean([r["feet_end"] for r in rows])),
        "return_mean": float(np.mean([r["return"] for r in rows])),
        "successes": int(np.sum(succ)),
    }
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="all")
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--prior", action="store_true", help="evaluate zero-residual prior only")
    p.add_argument("--cmd-vx", type=float, default=0.40)
    p.add_argument("--recover-tilt-deg", type=float, default=25.0)
    p.add_argument("--no-rider", action="store_true", help="evaluate walk with no rider body")
    args = p.parse_args()
    tasks = ["crouch", "standup", "recover", "walk"] if args.task == "all" else [args.task]
    for task in tasks:
        s = evaluate(
            task,
            episodes=args.episodes,
            use_policy=not args.prior,
            cmd_vx=args.cmd_vx,
            recover_tilt_deg=args.recover_tilt_deg,
            rider=not args.no_rider,
        )
        print(
            f"{s['task']}: policy={s['policy']} success={s['successes']}/{s['episodes']} "
            f"vx={s['vx_mean']:.3f} z_end={s['z_end_mean']:.3f} feet={s['feet_end_mean']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
