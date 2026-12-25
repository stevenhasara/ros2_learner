"""Behavior-clone the zero-residual skill prior into a PPO checkpoint."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from stable_baselines3 import PPO

from crx_hexapod.skill_env import CrxHexapodSkillEnv
from crx_hexapod.train import POLICY_DIR, policy_path, train_task


def collect(task: str, steps: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    env = CrxHexapodSkillEnv(task=task, max_episode_steps=300)
    obs, _ = env.reset(seed=seed)
    obses, acts = [], []
    for i in range(steps):
        a = env.zero_residual()
        obses.append(obs.copy())
        acts.append(a.copy())
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset(seed=seed + i + 1)
    env.close()
    return np.asarray(obses, dtype=np.float32), np.asarray(acts, dtype=np.float32)


def clone(task: str, steps: int = 4000, epochs: int = 8) -> None:
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    path = policy_path(task)
    if not path.is_file():
        train_task(task, steps=2048, n_envs=2)
    env = CrxHexapodSkillEnv(task=task)
    model = PPO.load(str(path), env=env, device="cpu")
    obs, act = collect(task, steps)
    obs_t = torch.as_tensor(obs)
    act_t = torch.as_tensor(act)
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    model.policy.train()
    n = obs_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, 256):
            idx = perm[i : i + 256]
            dist = model.policy.get_distribution(obs_t[idx])
            # Squash is identity for SB3 Gaussian; mean action should match prior.
            pred = dist.distribution.mean
            loss = torch.mean((pred - act_t[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"{task} bc epoch {ep+1}/{epochs} mse={np.mean(losses):.5f}")
    model.policy.eval()
    model.save(str(path))
    env.close()
    print(f"saved cloned {path}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="crouch")
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    clone(args.task, steps=args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
