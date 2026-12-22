"""Minimal pytest wrapper around the headless smoke test."""

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")


def test_smoke():
    from crx_hexapod.smoke_test import main

    assert main() == 0
