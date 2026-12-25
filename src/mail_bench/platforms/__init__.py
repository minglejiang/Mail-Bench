"""The two simulators."""

from __future__ import annotations


def scene_adapter(platform: str):
    """The platform's adapter, its simulator not yet imported."""
    if platform == "libero":
        from .libero import LiberoScene

        return LiberoScene
    from .robocasa import RoboCasaScene

    return RoboCasaScene
