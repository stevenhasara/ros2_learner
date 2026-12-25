# CRX Hexapod (MuJoCo)

Six Fanuc **CRX-5iA** arms mounted on the underside of a free-floating rectangular platform, used as inverted legs. Kinematics-only control: RL actions set joint position targets each step (no Fanuc controller / ROS / teach pendant).

## Quick start

```bash
cd crx_hexapod
pip install -e .
export MUJOCO_GL=osmesa   # headless
crx-hexapod-smoke
# or:
python -m crx_hexapod.smoke_test
```

Gymnasium:

```python
import gymnasium as gym
import crx_hexapod  # registers CrxHexapod-v0
env = gym.make("CrxHexapod-v0", render_mode="rgb_array")
obs, info = env.reset()
```

## Layout

| Item | Value |
|------|--------|
| Platform | **0.95 × 0.65 × 0.04 m**, **66.7 kg** (6061 aluminum plate) |
| Rider | Steven's mesh in a slight squat, on a separate free 80 kg physics body. Feet are not fixed. |
| Legs | 4 corners + 2 mid-side, inverted and yawed so J1 = 0 points each shoulder outward |
| Foot | 2 in (0.0508 m) post + 6 in Ø half-sphere intent (r = 0.0762 m sphere collision) |
| Stand | Outward splay on the six rubber feet; J3 elbow held below 170° |
| DOF | 6 legs × 6 joints = 36 |

## Sources

Arm MJCF / meshes from [MuJoCo Menagerie `fanuc_crx5ia`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/fanuc_crx5ia) (Apache-2.0), derived from [FANUC `fanuc_description`](https://github.com/FANUC-CORPORATION/fanuc_description). See `crx_hexapod/assets/FANUC_CRX5IA_LICENSE`.

## Skills

```bash
pip install -e ".[rl]"
python -m crx_hexapod.play --task crouch
python -m crx_hexapod.play --task standup
python -m crx_hexapod.play --task recover --recover-tilt-deg 18
python -m crx_hexapod.play --task walk --cmd-vx 0.35
python -m crx_hexapod.eval_skills --episodes 12 --cmd-vx 0.35 --recover-tilt-deg 18
python -m crx_hexapod.eval_skills --task walk --no-rider --episodes 12 --cmd-vx 0.35
```

With Steven's approved surfer mesh on the free physics body: crouch and stand-up 12/12. Recovery is 0/12 from 25° tips. The mesh is a slight squat, with the knees bent and the arms out. The Santa hat sits lower on the new head.

The rider faces +Y. Each collision foot half-length along that front-to-back axis is 0.13 m. Sideways foot size is 0.09 m. The rider walk uses a 10-second trial. With the rider and J5 and J6 locked, after 4 million training steps from the morning policy, the 12-trial mean forward distance is 0.98 m and the best is 1.13 m. The rider stayed on in 12/12 trials. Every trial ended when the platform sank below 0.95 m. Mean absolute action is 0.93. A checkpoint at 1.7 million steps stayed above 0.95 m in 9/12 trials and averaged 0.86 m, and the rider fell in 2/12. The morning policy on these short feet tipped the rider in 12/12 trials and averaged 0.59 m.

With no rider and J5 and J6 locked, the walk stays above 0.95 m in 12/12 trials. Mean forward distance is 8.72 m and the best is 8.85 m. Every trial stayed up for the full 900 steps.

Regenerate scene XML:

```bash
python scripts/generate_hexapod_mjcf.py
```
