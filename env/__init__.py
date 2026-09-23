"""Environment package: track geometry and the Gymnasium racing environment.

``Track`` (this package's ``track`` module) is always importable.  ``CarRacingEnv``
lives in ``car_env`` and depends on gymnasium plus the physics package, so it is
imported defensively: a partial checkout, a missing optional dependency, or a
module that has not been written yet must not stop ``from car_racing.env import
Track`` from working.

If ``CarRacingEnv`` failed to import, the name is still present but raises the
original error when called, so the failure is reported where it is used rather
than silently at import time.
"""

from __future__ import annotations

from .track import Track

__all__ = ["Track", "CarRacingEnv", "make_env"]

try:  # pragma: no cover - exercised only on a partial checkout
    from .car_env import CarRacingEnv, make_env  # type: ignore[assignment]
except ImportError as _exc:  # pragma: no cover
    _IMPORT_ERROR = _exc

    def _unavailable(*_args, **_kwargs):
        raise ImportError(
            "car_racing.env.car_env is unavailable: "
            f"{_IMPORT_ERROR}"
        ) from _IMPORT_ERROR

    class CarRacingEnv:  # type: ignore[no-redef]
        """Placeholder raised when ``car_env`` could not be imported."""

        def __init__(self, *args, **kwargs):
            _unavailable()

    def make_env(*args, **kwargs):  # type: ignore[no-redef]
        """Placeholder raised when ``car_env`` could not be imported."""
        _unavailable()
