"""Train PPO policies for hexapod skills (CPU-friendly)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from crx_hexapod.skill_env import TASKS, CrxHexapodSkillEnv

POLICY_DIR = Path(__file__).resolve().parent / "policies"

DEFAULT_STEPS = {
    "crouch": 40_000,
    "stand": 30_000,
    "standup": 80_000,
    "recover": 250_000,
    "walk": 400_000,
}


def policy_path(task: str, rider: bool = True) -> Path:
    if task == "walk" and not rider:
        return POLICY_DIR / "walk_norider_ppo.zip"
    return POLICY_DIR / f"{task}_ppo.zip"


def make_env(task: str, cmd_vx: float, recover_tilt_deg: float, rider: bool = True):
    def _thunk():
        return CrxHexapodSkillEnv(
            task=task,
            cmd_vx=cmd_vx,
            recover_tilt_deg=recover_tilt_deg,
            max_episode_steps=(500 if rider else 900) if task == "walk" else 400,
            rider=rider,
        )

    return _thunk


def _walk_score(model, cmd_vx: float, episodes: int = 6, rider: bool = True) -> tuple[int, float]:
    """Stay-up count first, then mean forward distance.

    With the rider, a trial counts only if the platform stays up and the rider
    stays on the deck and upright.
    """
    stayed = 0
    dists = []
    for seed in range(episodes):
        env = CrxHexapodSkillEnv(
            task="walk",
            cmd_vx=cmd_vx,
            max_episode_steps=500 if rider else 900,
            rider=rider,
        )
        obs, info = env.reset(seed=seed)
        done = False
        min_z = 9.0
        min_rider_up = 9.0
        rider_fell = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            min_z = min(min_z, float(info["platform_height"]))
            if rider:
                state = env._rider_deck_state()
                min_rider_up = min(min_rider_up, float(state["upright"]))
                # Match the walk termination: a one-step contact flicker is not a fall.
                if state["upright"] < 0.45 or env._rider_off_steps >= 8:
                    rider_fell = True
            done = bool(term or trunc)
        rider_ok = (not rider) or (
            (not rider_fell)
            and float(env._rider_deck_state()["on_deck"]) > 0.5
            and min_rider_up >= 0.45
        )
        if min_z >= 0.95 and float(info["platform_height"]) >= 0.95 and rider_ok:
            stayed += 1
        dists.append(float(info["forward"]))
        env.close()
    return stayed, float(sum(dists) / len(dists))


def _walk_better(stay: int, dist: float, best_stay: int, best_dist: float) -> bool:
    if stay != best_stay:
        return stay > best_stay
    return dist > best_dist


def train_task(
    task: str,
    steps: int,
    n_envs: int = 4,
    cmd_vx: float = 0.30,
    recover_tilt_deg: float = 50.0,
    seed: int = 0,
    rider: bool = True,
    learning_rate: float = 3e-4,
    log_std: float | None = None,
) -> Path:
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        make_env(task, cmd_vx, recover_tilt_deg, rider=rider),
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=DummyVecEnv,
    )
    env = VecMonitor(env)
    # Hold/stand-up priors already work; keep exploration small so PPO does not
    # kick the robot over. Recover/walk need larger residuals.
    if log_std is None:
        log_std = -2.5 if task in ("crouch", "stand", "standup") else (-1.8 if task == "walk" else -0.5)
    out = policy_path(task, rider=rider)
    resume = out
    # Rider walk starts from the stay-up no-rider policy when asked to.
    if task == "walk" and rider and not out.is_file():
        norider = policy_path("walk", rider=False)
        if norider.is_file():
            resume = norider
    if resume.is_file():
        model = PPO.load(str(resume), env=env, device="cpu")
        model.learning_rate = float(learning_rate)
        model.lr_schedule = FloatSchedule(model.learning_rate)
        if log_std is not None:
            model.policy.log_std.data.fill_(float(log_std))
        print(f"resuming {resume}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=seed,
            n_steps=512,
            batch_size=256,
            gamma=0.99,
            learning_rate=learning_rate,
            clip_range=0.2,
            ent_coef=0.0 if task in ("crouch", "stand", "standup") else 0.005,
            device="cpu",
            policy_kwargs={"net_arch": [256, 256], "log_std_init": log_std},
        )
    # Keep the checkpoint that stays up more often, then the one that walks farther.
    if task == "walk":
        best_stay, best_dist = _walk_score(model, cmd_vx, rider=rider)
        print(f"walk start: stay-up {best_stay}/6 mean distance {best_dist:.3f}")
        best_path = POLICY_DIR / ("walk_norider_ppo_best.zip" if not rider else "walk_ppo_best.zip")
        model.save(str(best_path))
        chunk = 50_000
        trained = 0
        while trained < int(steps):
            n = min(chunk, int(steps) - trained)
            model.learn(total_timesteps=n, progress_bar=False, reset_num_timesteps=False)
            trained += n
            stay, dist = _walk_score(model, cmd_vx, rider=rider)
            print(f"walk checkpoint {trained}: stay-up {stay}/6 mean distance {dist:.3f}")
            if _walk_better(stay, dist, best_stay, best_dist):
                best_stay, best_dist = stay, dist
                model.save(str(best_path))
        if best_path.is_file():
            model = PPO.load(str(best_path), env=env, device="cpu")
    else:
        model.learn(total_timesteps=int(steps), progress_bar=False, reset_num_timesteps=False)
    model.save(str(out))
    meta = {
        "task": task,
        "steps": int(steps),
        "cmd_vx": cmd_vx,
        "recover_tilt_deg": recover_tilt_deg,
        "n_envs": n_envs,
        "rider": rider,
    }
    meta_name = "walk_norider_ppo.json" if task == "walk" and not rider else f"{task}_ppo.json"
    (POLICY_DIR / meta_name).write_text(json.dumps(meta, indent=2))
    env.close()
    print(f"saved {out}")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Train hexapod skill policies with PPO")
    p.add_argument("--task", choices=[*TASKS, "all"], default="all")
    p.add_argument("--steps", type=int, default=0, help="override timesteps per task")
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--cmd-vx", type=float, default=0.30)
    p.add_argument("--recover-tilt-deg", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--log-std", type=float, default=None, help="override policy log std after resume")
    p.add_argument("--no-rider", action="store_true", help="train walk without the rider body")
    args = p.parse_args()

    tasks = list(TASKS) if args.task == "all" else [args.task]
    # Curriculum order requested: crouch, stand-up, recover, walk. Stand is optional hold.
    order = ["crouch", "standup", "recover", "walk", "stand"]
    tasks = [t for t in order if t in tasks]
    for task in tasks:
        steps = args.steps or DEFAULT_STEPS[task]
        print(f"=== training {task} for {steps} steps ===")
        train_task(
            task,
            steps=steps,
            n_envs=args.n_envs,
            cmd_vx=args.cmd_vx,
            recover_tilt_deg=args.recover_tilt_deg,
            seed=args.seed,
            rider=not args.no_rider,
            learning_rate=args.learning_rate,
            log_std=args.log_std,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
