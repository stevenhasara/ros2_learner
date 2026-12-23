#!/usr/bin/env python3
"""Record short offscreen clips for crouch, stand-up, recover, and walk."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

from crx_hexapod.eval_skills import load_policy
from crx_hexapod.skill_env import CrxHexapodSkillEnv

MEDIA_DEFAULT = Path("/tmp/hexapod_skill_clips")


def _write_mp4(frames: list[np.ndarray], path: Path, fps: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")


def record_task(
    task: str,
    out: Path,
    seconds: float,
    cmd_vx: float,
    use_policy: bool,
    recover_tilt_deg: float = 35.0,
) -> dict:
    model = load_policy(task) if use_policy else None
    env = CrxHexapodSkillEnv(
        task=task,
        cmd_vx=cmd_vx,
        recover_tilt_deg=recover_tilt_deg,
        render_mode="rgb_array",
        max_episode_steps=int(seconds / 0.02) + 5,
    )
    obs, info = env.reset(seed=0)
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, cam)
    cam.distance = 3.3
    cam.azimuth = 140
    cam.elevation = -16

    frames: list[np.ndarray] = []
    n = int(seconds * 25)
    stats = {"task": task, "policy": model is not None, "vx": [], "z": []}
    for i in range(n):
        for _ in range(2):  # 50 Hz env, 25 fps video
            if model is None:
                action = env.zero_residual()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        look_z = 0.45 if task in ("crouch", "recover") else 0.70
        cam.lookat[:] = [float(env.data.qpos[0]), float(env.data.qpos[1]), look_z]
        if task == "walk":
            cam.azimuth = 125
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render())
        stats["vx"].append(float(info["vx"]))
        stats["z"].append(float(info["platform_height"]))
        if term or trunc:
            # hold last frame briefly
            while len(frames) < n:
                frames.append(frames[-1])
            break

    renderer.close()
    env.close()
    _write_mp4(frames, out)
    stats["vx_mean"] = float(np.mean(stats["vx"])) if stats["vx"] else 0.0
    stats["z_end"] = float(stats["z"][-1]) if stats["z"] else 0.0
    stats["path"] = str(out)
    stats["bytes"] = out.stat().st_size
    return stats


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=MEDIA_DEFAULT)
    p.add_argument("--prior", action="store_true")
    p.add_argument("--cmd-vx", type=float, default=0.28)
    p.add_argument("--recover-tilt-deg", type=float, default=35.0)
    args = p.parse_args()
    clips = {
        "crouch": ("hexapod-crouch.mp4", 3.0),
        "standup": ("hexapod-stand-up.mp4", 4.0),
        "recover": ("hexapod-recover.mp4", 6.0),
        "walk": ("hexapod-walk.mp4", 5.0),
    }
    # Crouch / stand-up currently succeed with the reference controller.
    # Walk uses the PPO policy. Recover is recorded with the best checkpoint.
    prior_tasks = {"crouch", "standup"} if not args.prior else set(clips)
    for task, (name, secs) in clips.items():
        use_policy = (not args.prior) and (task not in prior_tasks)
        stats = record_task(
            task,
            args.out_dir / name,
            secs,
            args.cmd_vx,
            use_policy=use_policy,
            recover_tilt_deg=args.recover_tilt_deg,
        )
        print(
            f"{task}: wrote {stats['path']} ({stats['bytes']} B) "
            f"policy={stats['policy']} z_end={stats['z_end']:.3f} vx={stats['vx_mean']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
