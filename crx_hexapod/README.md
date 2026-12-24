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

With Steven's posed mesh on the free physics body: crouch and stand-up 12/12. Recovery is 0/12 from 25° tips. The knees in the visible mesh are bent.

With the rider and J5 and J6 locked, the previous walk mean forward distance was 4.05 m and the best was 5.84 m over 900-step trials. Seven of those trials stayed up for the full trial with the rider upright.

The rider now faces +Y, and each collision foot is a little shorter front-to-back: half-length 0.13 m instead of 0.16 m. Sideways foot size is unchanged. On a slow deck tilt, the rider falls at about 21° front-to-back, down from about 24°. Sideways, the fall angle stays about 31°.

With that rider, J5 and J6 locked, and a 10-second trial, the previous stay-up walk averaged 0.34 m. After raising the action scale to 1.20, mean forward distance is 0.55 m and the best is 0.98 m. The rider stayed on the deck and upright in 12/12 trials. The platform stayed above 0.95 m in 11/12. One trial ended when the platform sank below 0.95 m, with the rider still on the deck. A farther trained policy averaged 0.88 m and kept the rider on in 12/12, but the platform sank below 0.95 m in every trial, so it was not kept.

With no rider and J5 and J6 locked, the walk stays above 0.95 m in 12/12 trials. Mean forward distance is 8.72 m and the best is 8.85 m. Every trial stayed up for the full 900 steps.

Regenerate scene XML:

```bash
python scripts/generate_hexapod_mjcf.py
```
