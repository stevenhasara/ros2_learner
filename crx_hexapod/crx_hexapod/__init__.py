"""CRX-5iA hexapod MuJoCo / Gymnasium environment."""

from crx_hexapod.env import CrxHexapodEnv

__all__ = ["CrxHexapodEnv"]

try:
    from crx_hexapod.skill_env import CrxHexapodSkillEnv

    __all__.append("CrxHexapodSkillEnv")
except Exception:
    pass

try:
    from gymnasium.envs.registration import register

    register(
        id="CrxHexapod-v0",
        entry_point="crx_hexapod.env:CrxHexapodEnv",
        max_episode_steps=1000,
    )
except Exception:
    # Gymnasium optional at import time for tooling that only needs assets.
    pass
