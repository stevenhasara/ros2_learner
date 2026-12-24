#!/usr/bin/env python3
"""Generate hexapod.xml: free platform + 6 inverted CRX-5iA legs + feet + floor.

Source kinematics/meshes: Google DeepMind MuJoCo Menagerie fanuc_crx5ia
(Apache-2.0), derived from FANUC-CORPORATION/fanuc_description.
"""

from __future__ import annotations

import math
from pathlib import Path

# Platform (full extents). Sized for a chair (~0.95 x 0.65 m).
PLATFORM_LENGTH = 0.95  # m, long axis (X)
PLATFORM_WIDTH = 0.65  # m, short axis (Y)
PLATFORM_THICKNESS = 0.04  # m
# Solid 6061 aluminum plate: 0.95 * 0.65 * 0.04 * 2700 kg/m^3 ≈ 66.7 kg.
PLATFORM_DENSITY = 2700.0  # kg/m^3
PLATFORM_MASS = PLATFORM_LENGTH * PLATFORM_WIDTH * PLATFORM_THICKNESS * PLATFORM_DENSITY
# Visible rider is Steven's mesh, posed into a slight squat. The mesh is
# unrigged, so the knees are bent by deforming the vertices. Physics is a
# separate free body: wide collision feet, 80 kg, lower CoM, centered on
# the plate. A full-height CoM tips within a few centimeters of walking.
# Feet are not welded. The rider faces +Y. Foot length along Y is a little
# shorter than the side stance, so a fore-aft tip is easier than a sideways tip.
RIDER_MASS = 80.0  # kg
RIDER_NATIVE_HEIGHT = 0.908514  # m, posed mesh height
RIDER_HEIGHT = 1.75  # m, visible mesh
RIDER_SCALE = RIDER_HEIGHT / RIDER_NATIVE_HEIGHT
RIDER_COM_Z = 0.58  # m, physics CoM, same as the squat stand-in that could ride
RIDER_MESH_QUAT = "0.70710678 0.70710678 0 0"
# Posed head sits a little farther toward -Y than the T-pose.
RIDER_HAT_Y = -0.049 * RIDER_SCALE

# Mount inset from outer edges so bases clear the rim.
MOUNT_INSET = 0.08  # m

# Foot geometry (spec).
FOOT_POST_LENGTH = 0.0508  # 2 in, flange → hemisphere center
FOOT_RADIUS = 0.0762  # 3 in (6 in diameter half-sphere)
FOOT_POST_RADIUS = 0.015  # visual/collision post radius

# Outward stand. CRX order is J1..J6. J1 is the first shoulder (base yaw).
# Each mount is yawed so J1 = 0 points that shoulder and arm away from the
# platform center. J2/J3 splay the elbows and feet outside the mounts so the
# six arms point away from each other. J4=π/2 keeps each rubber foot lowest.
# J3 stays well below 170° (about 122° in this pose).
STAND_JOINTS = (0.0, 0.55, 2.1, 1.57, 0.0, 0.0)  # J1..J6, radians
# Platform center slightly above the settled height so feet drop onto the floor.
STAND_HEIGHT = 1.28  # m
# Crouch: lower than the outward stand, J1 still outward, J3 under 170°.
# The deeper previous crouch saturated J2 under the heavier deck and sank.
CROUCH_JOINTS = (0.0, 0.80, 2.15, 1.57, 0.0, 0.0)
CROUCH_HEIGHT = 1.16  # m, spawn height; settles near 1.12 m

LEG_NAMES = ("fl", "fr", "bl", "br", "ml", "mr")


def _quat_mul(q1: tuple[float, ...], q2: tuple[float, ...]) -> tuple[float, ...]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def mount_quat(x: float, y: float) -> str:
    """Invert the CRX, then yaw so J1=0 aims the first shoulder away from center.

    After the 180° invert, the arm's home reach is the local +X of the mount.
    Yawing that +X onto the mount's radial direction makes the outward shoulder
    pose J1 = 0, and makes neighboring arms point away from each other.
    """
    yaw = math.atan2(y, x)
    rx = (math.cos(math.pi / 2), math.sin(math.pi / 2), 0.0, 0.0)  # 180° about X
    rz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    w, qx, qy, qz = _quat_mul(rz, rx)
    return f"{w:.8f} {qx:.8f} {qy:.8f} {qz:.8f}"

# Mesh assets (shared; names match menagerie files without extension for MuJoCo).
VISUAL_MESHES = [
    "base_0",
    "base_1",
    "base_2",
    "base_3",
    "base_4",
    "j1_0",
    "j1_1",
    "j2",
    "j3_0",
    "j3_1",
    "j4_0",
    "j4_1",
    "j4_2",
    "j5_0",
    "j5_1",
    "j6_0",
    "j6_1",
]
COLLISION_MESHES = [
    "base_collision",
    "j1_collision",
    "j2_collision",
    "j3_collision",
    "j4_collision",
    "j5_collision",
    "j6_collision",
]


def mount_xy() -> dict[str, tuple[float, float]]:
    lx = 0.5 * PLATFORM_LENGTH - MOUNT_INSET
    ly = 0.5 * PLATFORM_WIDTH - MOUNT_INSET
    return {
        "fl": (lx, ly),
        "fr": (lx, -ly),
        "bl": (-lx, ly),
        "br": (-lx, -ly),
        "ml": (0.0, ly),
        "mr": (0.0, -ly),
    }


def arm_tree(prefix: str) -> str:
    """One CRX-5iA kinematic tree with unique names. No gravcomp (legs carry load)."""
    p = prefix
    return f"""
        <body name="{p}base_link" childclass="crx5ia">
          <inertial pos="-0.02329 -0.00113 0.04668" quat="0.0449243 0.766245 0.0103763 0.640893" mass="2.695"
            diaginertia="0.0100092 0.00872988 0.00387875"/>
          <geom class="visual" mesh="base_0" material="white"/>
          <geom class="visual" mesh="base_1" material="charcoal"/>
          <geom class="visual" mesh="base_2" material="black"/>
          <geom class="visual" mesh="base_3" material="dark_gray"/>
          <geom class="visual" mesh="base_4" material="light_gray"/>
          <geom class="collision" mesh="base_collision"/>
          <body name="{p}J1_link" pos="0 0 0.185">
            <inertial pos="-0.00223 -0.04084 -0.03" quat="0.457393 0.889238 -0.00217275 -0.00652995" mass="5.173"
              diaginertia="0.027101 0.0236098 0.0117026"/>
            <joint name="{p}J1" range="-3.4906585 3.4906585"/>
            <geom class="visual" pos="0 0 -0.185" mesh="j1_0" material="white"/>
            <geom class="visual" pos="0 0 -0.185" mesh="j1_1" material="green"/>
            <geom class="collision" pos="0 0 -0.185" quat="0.70710678 0 0 -0.70710678" mesh="j1_collision"/>
            <body name="{p}J2_link">
              <inertial pos="0.00013 -0.14378 0.18566" quat="0.999163 0.0407935 -0.000442901 -0.00311892" mass="5.014"
                diaginertia="0.183168 0.179784 0.0122821"/>
              <joint name="{p}J2" axis="0 1 0" range="-3.1398473 3.1398473"/>
              <geom class="visual" pos="0 0 -0.185" mesh="j2" material="white"/>
              <geom class="collision" pos="0 0 -0.185" quat="0.70710678 0 0 -0.70710678" mesh="j2_collision"/>
              <body name="{p}J3_link" pos="0 0 0.41">
                <inertial pos="0.0303 -0.01286 -0.0002" quat="0.540227 0.625239 0.332213 0.454824" mass="3.133"
                  diaginertia="0.00911124 0.00908195 0.00522878"/>
                <joint name="{p}J3" axis="0 -1 0" range="-1.1868239 4.3284165"/>
                <geom class="visual" pos="0 0 -0.595" mesh="j3_0" material="white"/>
                <geom class="visual" pos="0 0 -0.595" mesh="j3_1" material="green"/>
                <geom class="collision" pos="0 0 -0.595" quat="0.70710678 0 0 -0.70710678" mesh="j3_collision"/>
                <body name="{p}J4_link">
                  <inertial pos="0.28287 0.00109 0.00019" quat="-0.122803 0.6999 -0.100028 0.696459" mass="3.508"
                    diaginertia="0.0537928 0.0537804 0.00322269"/>
                  <joint name="{p}J4" class="wrist" axis="-1 0 0" range="-3.3161256 3.3161256"/>
                  <geom class="visual" pos="0 0 -0.595" mesh="j4_0" material="white"/>
                  <geom class="visual" pos="0 0 -0.595" mesh="j4_1" material="black"/>
                  <geom class="visual" pos="0 0 -0.595" mesh="j4_2" material="red"/>
                  <geom class="collision" pos="0 0 -0.595" quat="0.70710678 0 0 -0.70710678" mesh="j4_collision"/>
                  <body name="{p}J5_link" pos="0.43 0 0">
                    <inertial pos="0.01442 -0.09491 0.00164" quat="0.602561 0.44724 -0.578307 0.32009" mass="2.434"
                      diaginertia="0.00732803 0.00673403 0.00332064"/>
                    <joint name="{p}J5" class="wrist" axis="0 -1 0" range="-3.1398473 3.1398473"/>
                    <geom class="visual" pos="-0.43 0 -0.595" mesh="j5_0" material="white"/>
                    <geom class="visual" pos="-0.43 0 -0.595" mesh="j5_1" material="green"/>
                    <geom class="collision" pos="-0.43 0 -0.595" quat="0.70710678 0 0 -0.70710678" mesh="j5_collision"/>
                    <body name="{p}J6_link" pos="0 -0.13 0">
                      <inertial pos="0.10028 0.00052 2e-05" quat="0.703951 0.707615 0.04425 0.0421385" mass="1.272"
                        diaginertia="0.0014412 0.00139978 0.00135335"/>
                      <joint name="{p}J6" class="wrist" axis="-1 0 0" range="-3.9269908 3.9269908"/>
                      <geom class="visual" pos="-0.43 0.13 -0.595" mesh="j6_0" material="gray"/>
                      <geom class="visual" pos="-0.43 0.13 -0.595" mesh="j6_1" material="black"/>
                      <geom class="collision" mesh="j6_collision"/>
                      <site name="{p}flange" pos="0.145 0 0" quat="0.70710678 0 0.70710678 0"/>
                      <!-- Foot: 2 in post along flange +X to hemisphere center; sphere used for floor contact. -->
                      <body name="{p}foot" pos="0.145 0 0">
                        <geom name="{p}foot_post" class="foot_post"
                          fromto="0 0 0 {FOOT_POST_LENGTH} 0 0" size="{FOOT_POST_RADIUS}"/>
                        <geom name="{p}foot_sphere" class="foot_sphere"
                          pos="{FOOT_POST_LENGTH} 0 0" size="{FOOT_RADIUS}"/>
                        <site name="{p}foot_site" pos="{FOOT_POST_LENGTH} 0 0" size="{FOOT_RADIUS * 1.05:.4f}"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>"""


def actuators(prefix: str) -> str:
    p = prefix
    return f"""
    <position class="crx5ia" name="{p}J1" joint="{p}J1"/>
    <position class="crx5ia" name="{p}J2" joint="{p}J2"/>
    <position class="crx5ia" name="{p}J3" joint="{p}J3"/>
    <position class="wrist" name="{p}J4" joint="{p}J4"/>
    <position class="wrist_lock" name="{p}J5" joint="{p}J5"/>
    <position class="wrist_lock" name="{p}J6" joint="{p}J6"/>"""


def excludes(prefix: str) -> str:
    p = prefix
    return f"""
    <exclude body1="{p}base_link" body2="{p}J1_link"/>
    <exclude body1="{p}base_link" body2="{p}J2_link"/>
    <exclude body1="{p}J2_link" body2="{p}J4_link"/>"""


def build_xml(include_rider: bool = True) -> str:
    mounts = mount_xy()
    hx = 0.5 * PLATFORM_LENGTH
    hy = 0.5 * PLATFORM_WIDTH
    hz = 0.5 * PLATFORM_THICKNESS
    m_plat = PLATFORM_MASS
    ixx = (1.0 / 12.0) * m_plat * (PLATFORM_WIDTH**2 + PLATFORM_THICKNESS**2)
    iyy = (1.0 / 12.0) * m_plat * (PLATFORM_LENGTH**2 + PLATFORM_THICKNESS**2)
    izz = (1.0 / 12.0) * m_plat * (PLATFORM_LENGTH**2 + PLATFORM_WIDTH**2)
    # Physics body is separate from the visible mesh. Wide free feet and a
    # lower CoM keep the rider on the deck. The mesh only follows this body.
    rider_com_z = RIDER_COM_Z
    rider_hx, rider_hy, rider_hz = 0.16, 0.11, 0.56
    rider_ixx = (RIDER_MASS / 12.0) * ((2 * rider_hy) ** 2 + (2 * rider_hz) ** 2)
    rider_iyy = (RIDER_MASS / 12.0) * ((2 * rider_hx) ** 2 + (2 * rider_hz) ** 2)
    rider_izz = (RIDER_MASS / 12.0) * ((2 * rider_hx) ** 2 + (2 * rider_hy) ** 2)
    left_foot = (-0.16, 0.0, 0.022)
    right_foot = (0.16, 0.0, 0.022)
    # Half-size. Y is heel-to-toe, the rider's forward/backward axis.
    # 0.13 m is a little shorter than the previous 0.16 m. X stays 0.09 m.
    foot_half = (0.09, 0.13, 0.022)
    hat_z = RIDER_HEIGHT - 0.02

    mesh_assets = "\n".join(f'    <mesh file="{name}.obj"/>' for name in VISUAL_MESHES)
    coll_assets = "\n".join(
        f'    <mesh class="collision" file="{name}.stl"/>' for name in COLLISION_MESHES
    )

    legs_xml = []
    for name in LEG_NAMES:
        x, y = mounts[name]
        quat = mount_quat(x, y)
        # Mount on underside: local z = -hz (bottom face of plate).
        legs_xml.append(
            f"""
      <body name="leg_{name}_mount" pos="{x} {y} {-hz}" quat="{quat}">
        {arm_tree(f"{name}_")}
      </body>"""
        )

    # Stand keyframe: freejoint (7) + 6*6 joints in the foot-down folded pose.
    # Freejoint qpos: x y z qw qx qy qz
    joint_pose = " ".join(f"{v:.6g}" for v in STAND_JOINTS)
    qpos_joints = " ".join(joint_pose for _ in LEG_NAMES)
    ctrl = qpos_joints
    # Rider freejoint is world-frame and sits after the platform freejoint.
    # Rider is a top-level free body, so its qpos follows the platform and leg joints.
    stand_rider = f"0 0 {STAND_HEIGHT + hz:.6g} 1 0 0 0"
    crouch_rider = f"0 0 {CROUCH_HEIGHT + hz:.6g} 1 0 0 0"
    qpos = f"0 0 {STAND_HEIGHT} 1 0 0 0 {qpos_joints}"
    crouch_pose = " ".join(f"{v:.6g}" for v in CROUCH_JOINTS)
    crouch_joints = " ".join(crouch_pose for _ in LEG_NAMES)
    crouch_qpos = f"0 0 {CROUCH_HEIGHT} 1 0 0 0 {crouch_joints}"
    if include_rider:
        qpos = f"{qpos} {stand_rider}"
        crouch_qpos = f"{crouch_qpos} {crouch_rider}"

    sensors = "\n".join(
        f'    <touch name="{n}_foot_touch" site="{n}_foot_site"/>' for n in LEG_NAMES
    )

    return f"""<!--
  CRX hexapod platform — generated by scripts/generate_hexapod_mjcf.py
  Do not hand-edit; regenerate instead.

  Platform: {PLATFORM_LENGTH} m x {PLATFORM_WIDTH} m x {PLATFORM_THICKNESS} m, {PLATFORM_MASS:.1f} kg aluminum
  Rider: {"Steven's mesh in a slight squat, separate " + f"{RIDER_MASS:.0f}" + " kg physics body, feet not fixed" if include_rider else "none"}
  Outward stand: J1=0, arms splayed away from the platform center
  Foot: post {FOOT_POST_LENGTH} m, sphere radius {FOOT_RADIUS} m (half-sphere intent)
  Arm source: MuJoCo Menagerie fanuc_crx5ia (Apache-2.0) / FANUC fanuc_description
-->
<mujoco model="crx_hexapod">
  <compiler angle="radian" meshdir="meshes" texturedir="meshes" autolimits="true"/>

  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>

  <default>
    <default class="crx5ia">
      <material specular="0.5" shininess="0.25"/>
      <joint axis="0 0 1" armature="0.1" damping="2.0" frictionloss="0.1"/>
      <!-- Higher effort than the 5 kg Menagerie arm: six inverted legs carry the platform. -->
      <position inheritrange="1" kp="700" kv="45" forcerange="-320 320"/>
      <default class="wrist">
        <joint armature="0.02" damping="2.0" frictionloss="0.02"/>
        <position kp="200" kv="8" forcerange="-40 40"/>
      </default>
      <default class="wrist_lock">
        <joint armature="0.02" damping="4.0" frictionloss="0.05"/>
        <position kp="2000" kv="40" forcerange="-400 400"/>
      </default>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="collision">
        <geom type="mesh" group="3" contype="1" conaffinity="1"/>
        <mesh scale="0.001 0.001 0.001"/>
      </default>
      <site size="0.001" rgba="0.5 0.5 0.5 0.3" group="4"/>
    </default>
    <default class="foot_post">
      <geom type="cylinder" rgba="0.25 0.25 0.25 1" friction="1 0.5 0.1" mass="0.05"/>
    </default>
    <default class="foot_sphere">
      <geom type="sphere" rgba="0.15 0.15 0.15 1" friction="1.2 0.5 0.1" mass="0.2"
        solref="0.02 1" solimp="0.9 0.95 0.001"/>
    </default>
    <default class="platform_geom">
      <geom type="box" rgba="0.45 0.48 0.52 1" friction="2.2 0.6 0.08" mass="0"/>
    </default>
    <default class="rider_visual">
      <geom contype="0" conaffinity="0" mass="0" group="2"/>
    </default>
    <default class="rider_foot">
      <geom type="box" rgba="0.25 0.14 0.08 0" friction="3.2 0.8 0.12" condim="4" mass="0"
        solref="0.008 1" solimp="0.95 0.99 0.001"/>
    </default>
  </default>

  <statistic center="0 0 0.7" extent="1.8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="140" elevation="-25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>

    <material class="crx5ia" name="white" rgba="1 1 1 1"/>
    <material class="crx5ia" name="green" rgba="0.122 0.749 0.122 1"/>
    <material class="crx5ia" name="light_gray" rgba="0.8 0.8 0.8 1"/>
    <material class="crx5ia" name="gray" rgba="0.698 0.698 0.698 1"/>
    <material class="crx5ia" name="dark_gray" rgba="0.502 0.502 0.502 1"/>
    <material class="crx5ia" name="charcoal" rgba="0.278 0.278 0.278 1"/>
    <material class="crx5ia" name="black" rgba="0.102 0.102 0.102 1"/>
    <material class="crx5ia" name="red" rgba="1 0 0 1"/>
    {"" if not include_rider else '''<texture type="2d" name="rider_albedo" file="rider_albedo.png"/>
    <material name="rider_skin" texture="rider_albedo" specular="0.2" shininess="0.1"/>
    <material name="rider_domino" rgba="0.20 0.42 0.72 0"/>
    <material name="santa_red" rgba="0.75 0.05 0.08 1"/>
    <material name="santa_white" rgba="0.95 0.95 0.95 1"/>
    <mesh name="rider" file="rider_surf.obj" scale="''' + f"{RIDER_SCALE:.6f} {RIDER_SCALE:.6f} {RIDER_SCALE:.6f}" + '''"/>
    <mesh name="santa_hat" file="santa_hat.obj"/>'''}

{mesh_assets}
{coll_assets}
  </asset>

  <worldbody>
    <light pos="0 0 3"/>
    <light pos="1 1 2.5" dir="-0.3 -0.3 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane" friction="1.2 0.5 0.1"/>

    <body name="platform" pos="0 0 {STAND_HEIGHT}">
      <freejoint name="platform_free"/>
      <inertial pos="0 0 0" mass="{m_plat:.4f}"
        diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>
      <geom name="platform_plate" class="platform_geom" size="{hx} {hy} {hz}"/>
      <site name="platform_com" pos="0 0 0" size="0.02"/>
      <site name="rider_attach" pos="0 0 {hz}" size="0.03" rgba="0.95 0.75 0.15 1"/>
{"".join(legs_xml)}
    </body>

    {"" if not include_rider else f'''<!-- Visible mesh follows a separate free physics body. Feet are not welded. -->
    <body name="rider" pos="0 0 {STAND_HEIGHT + hz}">
      <freejoint name="rider_free"/>
      <inertial pos="0 0 {rider_com_z:.4f}" mass="{RIDER_MASS}"
        diaginertia="{rider_ixx:.4f} {rider_iyy:.4f} {rider_izz:.4f}"/>
      <geom name="rider_mesh" class="rider_visual" type="mesh" mesh="rider"
        quat="{RIDER_MESH_QUAT}" material="rider_skin"/>
      <geom name="rider_foot_left" class="rider_foot"
        pos="{left_foot[0]:.4f} {left_foot[1]:.4f} {left_foot[2]:.4f}" size="{foot_half[0]:.2f} {foot_half[1]:.2f} {foot_half[2]:.3f}"/>
      <geom name="rider_foot_right" class="rider_foot"
        pos="{right_foot[0]:.4f} {right_foot[1]:.4f} {right_foot[2]:.4f}" size="{foot_half[0]:.2f} {foot_half[1]:.2f} {foot_half[2]:.3f}"/>
      <geom name="santa_hat" class="rider_visual" type="mesh" mesh="santa_hat"
        pos="0 {RIDER_HAT_Y:.4f} {hat_z:.4f}" material="santa_red"/>
      <geom name="santa_brim" class="rider_visual" type="cylinder"
        pos="0 {RIDER_HAT_Y:.4f} {hat_z:.4f}" size="0.12 0.016" material="santa_white"/>
      <geom name="santa_pom" class="rider_visual" type="sphere"
        pos="0 {RIDER_HAT_Y:.4f} {hat_z + 0.23:.4f}" size="0.032" material="santa_white"/>
    </body>'''}
  </worldbody>

  <contact>
{"".join(excludes(f"{n}_") for n in LEG_NAMES)}
  </contact>

  <actuator>
{"".join(actuators(f"{n}_") for n in LEG_NAMES)}
  </actuator>

  <sensor>
{sensors}
  </sensor>

  <keyframe>
    <key name="stand" qpos="{qpos}" ctrl="{ctrl}"/>
    <key name="crouch" qpos="{crouch_qpos}" ctrl="{crouch_joints}"/>
  </keyframe>
</mujoco>
"""


def main() -> None:
    assets = Path(__file__).resolve().parents[1] / "crx_hexapod" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    rider_out = assets / "hexapod.xml"
    rider_out.write_text(build_xml(include_rider=True))
    print(f"Wrote {rider_out}")
    norider_out = assets / "hexapod_norider.xml"
    norider_out.write_text(build_xml(include_rider=False))
    print(f"Wrote {norider_out}")


if __name__ == "__main__":
    main()
