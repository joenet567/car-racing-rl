"""Pygame renderer, telemetry overlay and the two viewer scripts.

``Renderer`` is exported eagerly (it only needs pygame, and creates no window
until it is instantiated).  ``ManualDriver`` / ``PurePursuitDriver`` and the
``main`` entry points are resolved lazily through ``__getattr__`` so that
``import car_racing.viz`` does not drag in gymnasium or stable-baselines3 --
the env imports this package from inside its own render path, and a circular
or heavyweight import there would be paid on every worker process.

Nothing in this package touches the display at import time.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "Renderer",
    "COLORS",
    "ManualDriver",
    "LapTimer",
    "PurePursuitDriver",
    "manual_drive_main",
    "watch_main",
]

from .render import COLORS, Renderer


def __getattr__(name: str) -> Any:
    """Import the heavier submodules only when one of their names is used."""
    if name in ("ManualDriver", "LapTimer"):
        from . import manual_drive

        return getattr(manual_drive, name)
    if name == "manual_drive_main":
        from .manual_drive import main

        return main
    if name == "PurePursuitDriver":
        from .watch import PurePursuitDriver

        return PurePursuitDriver
    if name == "watch_main":
        from .watch import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
