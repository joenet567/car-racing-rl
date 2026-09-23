"""Pygame renderer: the circuit, the car, and a live telemetry sidebar.

The renderer is deliberately passive -- it owns no simulation state.  Every
frame it is handed a :class:`~car_racing.physics.car.CarState`, the car's
telemetry dict and the environment's ``info`` dict, and it draws them.  That
means the same class serves three callers with no special cases:

* :class:`car_racing.env.car_env.CarRacingEnv` in ``human`` / ``rgb_array`` mode,
* :mod:`car_racing.viz.manual_drive`, which has no gym env at all,
* :mod:`car_racing.viz.watch`, which adds its own status text via ``extras``.

Because those callers feed dicts of varying completeness (the env's ``lean``
info level drops four keys, manual driving has no ``params``), **every lookup
here is a ``.get()`` with a sensible default**.  A missing key must never take
the window down mid-race.

Layout: a map area on the left and a fixed-width dark stats panel on the right
(``render.panel_width``).  The static parts of the map -- asphalt band, kerbs,
edge lines, checkpoints, start/finish -- are rendered once into a cached
background surface and blitted each frame; only the trail, lidar fan, car and
panel are redrawn.  With a chase camera (``render.follow_car``) the transform
changes every frame, so the cache is keyed on the transform and rebuilt when it
moves.

Headless safety: importing this module never touches the display.  Only
:meth:`Renderer.__init__` calls ``pygame.display.set_mode``, and if that fails
(no video device) it falls back to an off-screen surface so ``rgb_array`` /
``save_png`` still work on a headless box.
"""

from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame

__all__ = ["Renderer", "COLORS"]

G = 9.80665

# --------------------------------------------------------------------------
# Palette.  One dict so the whole tool can be re-themed from a single place.
# --------------------------------------------------------------------------
COLORS: Dict[str, Tuple[int, int, int]] = {
    # chrome
    "panel_bg": (17, 19, 23),
    "panel_card": (26, 29, 35),
    "panel_edge": (46, 50, 58),
    "rule": (38, 42, 50),
    # map
    "grass": (26, 40, 28),
    "grass_dark": (21, 33, 23),
    "asphalt": (58, 62, 68),
    "asphalt_light": (70, 74, 81),
    "edge_line": (233, 237, 242),
    "centre_line": (104, 111, 122),
    "checkpoint": (96, 104, 116),
    "kerb_a": (196, 58, 54),
    "kerb_b": (236, 238, 240),
    # text
    "text": (228, 233, 240),
    "muted": (128, 138, 152),
    "dim": (84, 92, 104),
    # accents
    "accent": (88, 166, 255),
    "green": (62, 206, 120),
    "red": (238, 80, 80),
    "yellow": (248, 200, 64),
    "orange": (246, 150, 58),
    "purple": (178, 130, 255),
    # objects
    "trail": (250, 206, 84),
    "lidar": (120, 200, 255),
    "car_body": (226, 78, 68),
    "car_edge": (255, 186, 178),
    "car_glass": (72, 96, 130),
    "tyre": (26, 28, 32),
    "shadow": (10, 12, 14),
}

# The car outline in body-local units of (length, width): +x forward, +y left.
_CAR_BODY = (
    (-0.50, -0.40),
    (-0.42, -0.50),
    (0.16, -0.50),
    (0.44, -0.32),
    (0.50, -0.10),
    (0.50, 0.10),
    (0.44, 0.32),
    (0.16, 0.50),
    (-0.42, 0.50),
    (-0.50, 0.40),
)
# The cockpit sits behind the centre so that which end is the nose is obvious
# even when the car is only ~20 px long.
_CAR_GLASS = (
    (-0.22, -0.21),
    (-0.02, -0.17),
    (0.04, 0.0),
    (-0.02, 0.17),
    (-0.22, 0.21),
)
# Wheel centres in the same units; the front pair is steered.
_WHEELS = ((0.34, -0.50, True), (0.34, 0.50, True), (-0.32, -0.50, False), (-0.32, 0.50, False))

# A car 4 m long on a 900 m oval is ~6 px: below this many pixels the car shape
# is scaled up so it stays readable.  Purely cosmetic, never fed back to physics.
_MIN_CAR_PX = 22.0

# Chase-camera field of view in metres across the shorter map dimension.
_FOLLOW_VIEW_M = 130.0

# Height each panel section consumes, so the layout can tell in advance whether
# the next one still fits above the footer.  These match what the `_panel_*`
# methods actually advance the cursor by; keep them in sync when editing one.
_SECTION_H = {"speed": 98, "inputs": 109, "timing": 121, "grip": 143, "params": 78}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _f(value: Any, default: float = 0.0) -> float:
    """``float(value)`` that never raises and never returns NaN/inf."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _fmt_time(seconds: Optional[float], blank: str = "--:--.---") -> str:
    """``73.4213`` -> ``"1:13.421"``; ``None``/garbage -> ``blank``."""
    if seconds is None:
        return blank
    value = _f(seconds, -1.0)
    if value < 0.0:
        return blank
    minutes = int(value // 60)
    rest = value - minutes * 60
    return f"{minutes:d}:{rest:06.3f}"


def _fmt_delta(delta: Optional[float]) -> str:
    """Signed lap delta, always with an explicit sign; ``None`` -> ``--.---``."""
    if delta is None:
        return "--.---"
    value = _f(delta)
    return f"{value:+.3f}"


# Eight-point compass rose, indexed by round(bearing / 45).
_CARDINALS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _bearing(heading_deg: float) -> float:
    """World heading (0 = +x = east, counter-clockwise) -> compass bearing.

    The physics uses the maths convention; a compass reads clockwise from
    north.  North is world +y (map up), so bearing = 90 - heading.
    """
    bearing = (90.0 - _f(heading_deg)) % 360.0
    # 359.96 must not print as "360.0".
    return 0.0 if bearing >= 359.95 else bearing


def _area(points: np.ndarray) -> float:
    """Signed area of a closed polygon (shoelace); sign follows the winding."""
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _lerp_color(a: Sequence[int], b: Sequence[int], t: float) -> Tuple[int, int, int]:
    """Linear blend between two RGB triples; ``t`` is clamped to [0, 1]."""
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def _usage_color(usage: float) -> Tuple[int, int, int]:
    """Green below ~70 % of the friction circle, amber, then red at the limit."""
    if usage <= 0.7:
        return _lerp_color(COLORS["green"], COLORS["yellow"], usage / 0.7)
    return _lerp_color(COLORS["yellow"], COLORS["red"], (usage - 0.7) / 0.3)


class Renderer:
    """Draws one frame of the simulation into a pygame window or surface.

    Args:
        track: the :class:`~car_racing.env.track.Track` being driven.
        cfg: the full config dict (``render``, ``env`` and ``car`` are read).
        caption: window title.
        display: ``False`` renders off-screen only (no window), which is what
            video recording on a headless machine wants.
        size: ``(width, height)`` override for ``render.width/height``.
    """

    def __init__(
        self,
        track: Any,
        cfg: Optional[Dict[str, Any]] = None,
        caption: str = "car_racing",
        display: bool = True,
        size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.track = track
        self.cfg: Dict[str, Any] = cfg if isinstance(cfg, dict) else {}
        rcfg = self.cfg.get("render", {}) or {}
        ecfg = self.cfg.get("env", {}) or {}

        width = int(_f(size[0] if size else rcfg.get("width", 1280), 1280))
        height = int(_f(size[1] if size else rcfg.get("height", 760), 760))
        self.width = max(480, width)
        self.height = max(360, height)
        panel = int(_f(rcfg.get("panel_width", 330), 330))
        # Always leave at least half the window for the map.
        self.panel_width = int(max(220, min(panel, self.width // 2)))

        self.fps = int(_f(rcfg.get("fps", 60), 60)) or 60
        self.show_lidar = bool(rcfg.get("show_lidar", True))
        self.show_racing_line = bool(rcfg.get("show_racing_line", True))
        self.follow_car = bool(rcfg.get("follow_car", False))
        self.trail_length = max(0, int(_f(rcfg.get("trail_length", 260), 260)))
        self.follow_view_m = float(_f(rcfg.get("follow_view_m", _FOLLOW_VIEW_M), _FOLLOW_VIEW_M))

        scale_cfg = rcfg.get("scale", "auto")
        self.fixed_scale: Optional[float] = None
        if not (isinstance(scale_cfg, str) and scale_cfg.strip().lower() == "auto"):
            value = _f(scale_cfg, 0.0)
            if value > 0.0:
                self.fixed_scale = value

        # Lidar fan, mirroring the env's own construction so the rays drawn are
        # the rays the policy sees.
        n_lidar = max(1, int(_f(ecfg.get("n_lidar", 11), 11)))
        fov = math.radians(_f(ecfg.get("lidar_fov_deg", 180.0), 180.0))
        self.lidar_max_range = _f(ecfg.get("lidar_max_range", 80.0), 80.0)
        if n_lidar == 1:
            self._lidar_angles = np.zeros(1, dtype=np.float64)
        else:
            self._lidar_angles = np.linspace(-0.5 * fov, 0.5 * fov, n_lidar)

        # 0 = free practice ("LAP n"); manual_drive sets it to 0 after construction.
        self.laps_to_finish = int(_f(ecfg.get("laps_to_finish", 0), 0))
        # How often draw() is called, in Hz -- only used to label the time span
        # of the speed trace.  The env and watch.py draw once per env step, i.e.
        # every sim.dt * env.frame_skip seconds (30 Hz at the shipped config),
        # so that is the default; manual_drive draws once per display frame and
        # overwrites it with its own rate.
        scfg = self.cfg.get("sim", {}) or {}
        step_dt = _f(scfg.get("dt", 1.0 / 60.0), 1.0 / 60.0) * max(
            1, int(_f(ecfg.get("frame_skip", 1), 1))
        )
        self.sample_hz = 1.0 / max(step_dt, 1e-6)
        # Baseline for the "this parameter was randomised" highlight.
        self._base_params = {
            k: _f(v) for k, v in (self.cfg.get("car", {}) or {}).items() if isinstance(v, (int, float))
        }

        # ---- pygame -------------------------------------------------------
        pygame.font.init()
        self.headless = False
        surface: Optional[pygame.Surface] = None
        if display:
            try:
                pygame.display.init()
                surface = pygame.display.set_mode((self.width, self.height))
                pygame.display.set_caption(caption)
            except Exception as exc:  # no video device, remote session, ...
                warnings.warn(
                    f"no display available ({exc}); rendering off-screen",
                    RuntimeWarning,
                    stacklevel=2,
                )
                surface = None
        if surface is None:
            surface = pygame.Surface((self.width, self.height))
            self.headless = True
        self.surface: pygame.Surface = surface
        self._clock = pygame.time.Clock()

        self.map_rect = pygame.Rect(0, 0, self.width - self.panel_width, self.height)
        self.panel_rect = pygame.Rect(
            self.map_rect.width, 0, self.width - self.map_rect.width, self.height
        )
        self._fx = pygame.Surface(self.map_rect.size, pygame.SRCALPHA)

        self._fonts: Dict[Tuple[str, int, bool], pygame.font.Font] = {}

        # ---- transform + caches -------------------------------------------
        self._scale = 1.0
        self._wx0 = 0.0
        self._wy1 = 0.0
        self._bg: Optional[pygame.Surface] = None
        self._bg_key: Optional[Tuple[Any, ...]] = None
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=max(2, self.trail_length or 2))
        self._gg_hist: Deque[Tuple[float, float]] = deque(maxlen=48)
        self._speed_hist: Deque[float] = deque(maxlen=max(32, self.panel_width - 28))
        self._last_pos: Optional[Tuple[float, float]] = None

        # Live-delta bookkeeping (see _track_lap).  It is updated on every
        # draw(), not inside the timing widget, so a short window that drops
        # that section cannot lose a lap's profile.
        self._lap_samples: List[Tuple[float, float]] = []  # (lap fraction, lap time)
        self._best_profile: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._best_profile_time: Optional[float] = None
        self._prev_lap: Optional[int] = None
        self._prev_lap_time = 0.0
        self._prev_out_lap = False
        self._lap_frac = 0.0
        self._delta: Optional[float] = None

        self.frames = 0
        self._fit_transform()

    # ------------------------------------------------------------------
    # fonts
    # ------------------------------------------------------------------
    def _font(self, size: int, bold: bool = False, mono: bool = True) -> pygame.font.Font:
        """Cached font.  Consolas where available, pygame's default otherwise."""
        key = ("m" if mono else "s", int(size), bool(bold))
        cached = self._fonts.get(key)
        if cached is not None:
            return cached
        name = "consolas,dejavusansmono,couriernew" if mono else "segoeui,arial,dejavusans"
        font: Optional[pygame.font.Font] = None
        try:
            font = pygame.font.SysFont(name, int(size), bold=bold)
        except Exception:  # pragma: no cover - broken font cache
            font = None
        if font is None:
            font = pygame.font.Font(None, int(size * 1.15))
        self._fonts[key] = font
        return font

    def _text(
        self,
        text: str,
        pos: Tuple[int, int],
        size: int = 14,
        color: Sequence[int] = COLORS["text"],
        bold: bool = False,
        mono: bool = True,
        align: str = "left",
        surface: Optional[pygame.Surface] = None,
    ) -> pygame.Rect:
        """Blit one line of text; ``align`` is ``left`` / ``right`` / ``center``."""
        font = self._font(size, bold=bold, mono=mono)
        img = font.render(str(text), True, tuple(color))
        rect = img.get_rect()
        if align == "right":
            rect.topright = pos
        elif align == "center":
            rect.midtop = pos
        else:
            rect.topleft = pos
        (surface or self.surface).blit(img, rect)
        return rect

    # ------------------------------------------------------------------
    # world -> screen
    # ------------------------------------------------------------------
    def _fit_transform(self) -> None:
        """Scale/offset that fits the whole circuit into the map area."""
        minx, miny, maxx, maxy = getattr(self.track, "bounds", (0.0, 0.0, 1.0, 1.0))
        span_x = max(maxx - minx, 1e-3)
        span_y = max(maxy - miny, 1e-3)
        margin = 26.0
        avail_w = max(self.map_rect.width - 2 * margin, 32.0)
        avail_h = max(self.map_rect.height - 2 * margin, 32.0)
        self._fit_scale = min(avail_w / span_x, avail_h / span_y)
        self._fit_centre = (0.5 * (minx + maxx), 0.5 * (miny + maxy))
        if self.fixed_scale is not None:
            self._fit_scale = self.fixed_scale
        self._set_view(self._fit_scale, self._fit_centre)

    def _set_view(self, scale: float, centre: Tuple[float, float]) -> None:
        """Place ``centre`` (world) at the middle of the map area at ``scale``."""
        self._scale = max(float(scale), 1e-4)
        half_w = 0.5 * self.map_rect.width / self._scale
        half_h = 0.5 * self.map_rect.height / self._scale
        self._wx0 = centre[0] - half_w  # world x at the left edge of the map
        self._wy1 = centre[1] + half_h  # world y at the top edge of the map

    def _update_transform(self, car_x: float, car_y: float) -> None:
        """Chase the car when ``follow_car``, otherwise keep the fitted view."""
        if self.follow_car:
            scale = self.fixed_scale
            if scale is None:
                scale = min(self.map_rect.width, self.map_rect.height) / max(
                    self.follow_view_m, 1.0
                )
            self._set_view(scale, (car_x, car_y))
        else:
            self._set_view(self._fit_scale, self._fit_centre)

    def _w2s(self, points: Any, off: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """World ``(N, 2)`` metres -> screen pixels as float ``(N, 2)``.

        ``off`` defaults to the map rect origin (drawing onto ``self.surface``);
        pass ``(0, 0)`` when drawing onto a map-sized scratch surface.
        """
        arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        ox, oy = self.map_rect.topleft if off is None else off
        sx = (arr[:, 0] - self._wx0) * self._scale + ox
        sy = (self._wy1 - arr[:, 1]) * self._scale + oy
        return np.column_stack([sx, sy])

    def _pt(self, x: float, y: float, off: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
        """Single world point -> screen pixels."""
        ox, oy = self.map_rect.topleft if off is None else off
        return (
            (x - self._wx0) * self._scale + ox,
            (self._wy1 - y) * self._scale + oy,
        )

    @staticmethod
    def _poly(points: np.ndarray) -> List[Tuple[int, int]]:
        """numpy pixel array -> the list of int tuples pygame.draw wants."""
        return [(int(px), int(py)) for px, py in points]

    # ------------------------------------------------------------------
    # static map background
    # ------------------------------------------------------------------
    def set_track(self, track: Any) -> None:
        """Swap the circuit (manual_drive's Tab key) and refit the camera."""
        self.track = track
        self._bg = None
        self._bg_key = None
        self._trail.clear()
        self._last_pos = None
        # A lap profile only means something on the circuit it was driven on.
        self._reset_lap_tracking(forget_best=True)
        self._fit_transform()

    def _bg_surface(self) -> pygame.Surface:
        """The cached static map, rebuilt when the camera transform moves."""
        key = (
            round(self._scale, 6),
            round(self._wx0, 3),
            round(self._wy1, 3),
            self.map_rect.width,
            self.map_rect.height,
            id(self.track),
            self.show_racing_line,
        )
        if self._bg is not None and key == self._bg_key:
            return self._bg
        self._bg = self._build_background()
        self._bg_key = key
        return self._bg

    def _build_background(self) -> pygame.Surface:
        """Render grass, asphalt band, kerbs, edges, checkpoints, start line."""
        bg = pygame.Surface(self.map_rect.size)
        bg.fill(COLORS["grass"])
        track = self.track
        off = (0, 0)

        outer = self._w2s(getattr(track, "outer", np.zeros((0, 2))), off)
        inner = self._w2s(getattr(track, "inner", np.zeros((0, 2))), off)
        if len(outer) >= 3 and len(inner) >= 3:
            # `Track.outer`/`Track.inner` are the LEFT and RIGHT edges, which is
            # not the same as the enclosing/enclosed loop: on a counter-clockwise
            # centreline the left-hand normal points *into* the infield, so
            # `inner` is the geometric shell.  Decide by area instead of by name
            # so a clockwise track would also fill correctly.
            shell, hole = (inner, outer) if abs(_area(inner)) >= abs(_area(outer)) else (outer, inner)
            # A non-self-intersecting closed circuit is an annulus: fill the
            # shell with asphalt, then punch the infield back out.
            pygame.draw.polygon(bg, COLORS["asphalt"], self._poly(shell))
            pygame.draw.polygon(bg, COLORS["grass_dark"], self._poly(hole))

            self._draw_kerbs(bg, inner, outer)

            pygame.draw.lines(bg, COLORS["edge_line"], True, self._poly(outer), 2)
            pygame.draw.lines(bg, COLORS["edge_line"], True, self._poly(inner), 2)

        if self.show_racing_line:
            centre = self._w2s(getattr(track, "centerline", np.zeros((0, 2))), off)
            # dashed: draw every other pair of consecutive samples
            n = len(centre)
            step = max(1, int(round(3.0 / max(self.resample_spacing, 0.5))))
            for i in range(0, n - step, 2 * step):
                a = centre[i]
                b = centre[min(i + step, n - 1)]
                pygame.draw.line(
                    bg, COLORS["centre_line"], (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1
                )

        gates = getattr(track, "checkpoint_gates", None)
        if gates is not None and len(gates):
            for gate in gates[1:]:
                a = self._pt(float(gate[0][0]), float(gate[0][1]), off)
                b = self._pt(float(gate[1][0]), float(gate[1][1]), off)
                pygame.draw.line(
                    bg, COLORS["checkpoint"], (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1
                )
            self._draw_start_line(bg, gates[0], off)

        return bg

    @property
    def resample_spacing(self) -> float:
        """Centreline sample spacing in metres (used for dash lengths)."""
        return _f(getattr(self.track, "resample_spacing", 2.0), 2.0)

    def _draw_kerbs(self, bg: pygame.Surface, inner: np.ndarray, outer: np.ndarray) -> None:
        """Red/white rumble strips on the corners (where curvature is high)."""
        curvature = getattr(self.track, "curvature", None)
        if curvature is None or len(curvature) != len(inner):
            return
        # 1/80 m^-1 ~ a 80 m radius corner: everything tighter gets a kerb.
        mask = np.abs(np.asarray(curvature, dtype=np.float64)) > (1.0 / 80.0)
        if not mask.any():
            return
        width = max(2, int(round(1.2 * self._scale)))
        block = max(1, int(round(3.0 / max(self.resample_spacing, 0.5))))
        n = len(inner)
        for i in range(0, n - 1):
            if not mask[i]:
                continue
            color = COLORS["kerb_a"] if (i // block) % 2 == 0 else COLORS["kerb_b"]
            for edge in (inner, outer):
                a = edge[i]
                b = edge[i + 1]
                pygame.draw.line(
                    bg, color, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), width
                )

    def _draw_start_line(self, bg: pygame.Surface, gate: Any, off: Tuple[int, int]) -> None:
        """Checkered start/finish line across the first checkpoint gate."""
        a = np.asarray(gate[0], dtype=np.float64)
        b = np.asarray(gate[1], dtype=np.float64)
        pa = np.asarray(self._pt(float(a[0]), float(a[1]), off))
        pb = np.asarray(self._pt(float(b[0]), float(b[1]), off))
        span = pb - pa
        length = float(np.hypot(span[0], span[1]))
        if length < 2.0:
            return
        cells = max(4, int(length // 9) * 2)
        thickness = max(3, int(round(2.2 * self._scale)))
        for i in range(cells):
            p0 = pa + span * (i / cells)
            p1 = pa + span * ((i + 1) / cells)
            color = COLORS["kerb_b"] if i % 2 == 0 else (32, 34, 38)
            pygame.draw.line(
                bg, color, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), thickness
            )

    # ------------------------------------------------------------------
    # dynamic map layer
    # ------------------------------------------------------------------
    def _draw_trail(self, fx: pygame.Surface) -> None:
        """Breadcrumbs behind the car, fading out toward the oldest point."""
        if len(self._trail) < 2:
            return
        pts = self._w2s(np.asarray(self._trail, dtype=np.float64), (0, 0))
        n = len(pts)
        base = COLORS["trail"]
        for i in range(n - 1):
            t = (i + 1) / n  # 0 = oldest
            alpha = int(25 + 215 * t * t)
            width = 1 if t < 0.35 else 2
            pygame.draw.line(
                fx,
                (base[0], base[1], base[2], alpha),
                (int(pts[i][0]), int(pts[i][1])),
                (int(pts[i + 1][0]), int(pts[i + 1][1])),
                width,
            )

    def _draw_lidar(
        self, fx: pygame.Surface, x: float, y: float, heading: float, dists: Optional[Any]
    ) -> None:
        """The raycast fan, as translucent rays with a dot at each hit."""
        if dists is None:
            raycast = getattr(self.track, "raycast", None)
            if raycast is None:
                return
            try:
                dists = raycast(x, y, heading, self._lidar_angles, max_range=self.lidar_max_range)
            except Exception:  # a renderer must never take the sim down
                return
        d = np.asarray(dists, dtype=np.float64).ravel()
        if d.size == 0:
            return
        angles = self._lidar_angles
        if d.size != angles.size:  # caller supplied a different fan
            angles = np.linspace(angles[0], angles[-1], d.size) if d.size > 1 else np.zeros(1)
        world = np.asarray(angles, dtype=np.float64) + heading
        ex = x + d * np.cos(world)
        ey = y + d * np.sin(world)
        origin = self._pt(x, y, (0, 0))
        ends = self._w2s(np.column_stack([ex, ey]), (0, 0))
        lid = COLORS["lidar"]
        for (px, py), dist in zip(ends, d):
            # Short rays (a wall close ahead) are drawn more strongly.
            t = 1.0 - min(dist / max(self.lidar_max_range, 1e-6), 1.0)
            alpha = int(40 + 110 * t)
            pygame.draw.line(
                fx, (lid[0], lid[1], lid[2], alpha),
                (int(origin[0]), int(origin[1])), (int(px), int(py)), 1,
            )
            pygame.draw.circle(fx, (lid[0], lid[1], lid[2], 200), (int(px), int(py)), 2)

    def _draw_car(
        self, fx: pygame.Surface, x: float, y: float, heading: float,
        steer_deg: float, off_track: bool,
    ) -> None:
        """An oriented car body with steered front wheels and a drop shadow."""
        wheelbase = _f(self._base_params.get("wheelbase", 2.6), 2.6)
        length = max(3.6, wheelbase * 1.55)
        width = 1.9
        px_len = length * self._scale
        boost = max(1.0, _MIN_CAR_PX / max(px_len, 1e-6))  # keep it visible when zoomed out
        sl = length * boost
        sw = width * boost

        ch, sh = math.cos(heading), math.sin(heading)

        def to_screen(local: Sequence[Tuple[float, float]], dx: float = 0.0, dy: float = 0.0,
                      rot: float = 0.0) -> List[Tuple[int, int]]:
            """Body-local (fraction of length/width) -> screen pixels."""
            cr, sr = math.cos(rot), math.sin(rot)
            out = []
            for lx, ly in local:
                # local rotation (wheels), then body frame, then world
                ux, uy = lx * cr - ly * sr, lx * sr + ly * cr
                bx, by = ux * sl + dx * sl, uy * sw + dy * sw
                wx = x + bx * ch - by * sh
                wy = y + bx * sh + by * ch
                sx, sy = self._pt(wx, wy, (0, 0))
                out.append((int(sx), int(sy)))
            return out

        shadow = to_screen([(px + 0.0, py + 0.0) for px, py in _CAR_BODY])
        shadow = [(sx + 2, sy + 3) for sx, sy in shadow]
        pygame.draw.polygon(fx, (*COLORS["shadow"], 110), shadow)

        # wheels (front pair steered by the actual road-wheel angle)
        steer = math.radians(_f(steer_deg))
        wheel = ((-0.13, -0.09), (0.13, -0.09), (0.13, 0.09), (-0.13, 0.09))
        for wx_, wy_, front in _WHEELS:
            # Just outside the body edge: tucked under it the tyres are invisible,
            # and the steered front pair is the clearest read on what the car is
            # actually doing.
            pts = to_screen(wheel, dx=wx_, dy=wy_ * 1.09, rot=steer if front else 0.0)
            pygame.draw.polygon(fx, (*COLORS["tyre"], 255), pts)

        body_color = COLORS["red"] if off_track else COLORS["car_body"]
        body = to_screen(_CAR_BODY)
        pygame.draw.polygon(fx, (*body_color, 255), body)
        pygame.draw.polygon(fx, (*COLORS["car_edge"], 255), body, 1)
        pygame.draw.polygon(fx, (*COLORS["car_glass"], 255), to_screen(_CAR_GLASS))

    def _draw_map_overlay(self, info: Dict[str, Any], extras: Dict[str, Any]) -> None:
        """Track label, scale bar and any caller-supplied banner."""
        name = str(info.get("track_name", getattr(self.track, "name", "track")))
        total = _f(getattr(self.track, "total_length", 0.0))
        self._text(name.upper().replace("_", " "), (14, 12), size=19, bold=True, mono=False)
        sub = f"{total:.0f} m"
        cam = "chase" if self.follow_car else "fit"
        self._text(f"{sub}  -  {cam} cam  -  {self._scale:.2f} px/m",
                   (14, 34), size=12, color=COLORS["muted"])

        banner = extras.get("banner") or extras.get("status")
        line_y = 54
        if banner:
            self._text(str(banner), (14, line_y), size=14, color=COLORS["yellow"], bold=True)
            line_y += 22
        warning = extras.get("warning")
        if warning:
            # Something is wrong with what is being shown (e.g. a policy fed
            # unnormalised observations): a red plate, so it cannot be missed.
            font = self._font(14, bold=True, mono=False)
            img = font.render(str(warning), True, COLORS["text"])
            plate = img.get_rect(topleft=(14, line_y)).inflate(12, 6)
            pygame.draw.rect(self.surface, COLORS["red"], plate, border_radius=4)
            self.surface.blit(img, (14, line_y))

        # scale bar: a round number of metres, bottom-left of the map
        target_px = 130.0
        metres = target_px / max(self._scale, 1e-6)
        nice = 10.0 ** math.floor(math.log10(max(metres, 1.0)))
        for mult in (1.0, 2.0, 5.0, 10.0):
            if nice * mult >= metres:
                nice *= mult
                break
        bar = nice * self._scale
        y0 = self.map_rect.bottom - 24
        x0 = 16
        pygame.draw.line(self.surface, COLORS["text"], (x0, y0), (int(x0 + bar), y0), 2)
        pygame.draw.line(self.surface, COLORS["text"], (x0, y0 - 4), (x0, y0 + 4), 2)
        pygame.draw.line(self.surface, COLORS["text"],
                         (int(x0 + bar), y0 - 4), (int(x0 + bar), y0 + 4), 2)
        self._text(f"{nice:.0f} m", (x0, y0 - 20), size=12, color=COLORS["muted"])

        help_text = extras.get("help")
        if help_text:
            self._text(str(help_text), (16, self.map_rect.bottom - 44),
                       size=12, color=COLORS["dim"])

    # ------------------------------------------------------------------
    # lap timing bookkeeping
    # ------------------------------------------------------------------
    def _reset_lap_tracking(self, forget_best: bool = False) -> None:
        """Drop the lap in progress (and, on a track change, the best lap)."""
        self._lap_samples = []
        self._prev_lap = None
        self._prev_lap_time = 0.0
        self._prev_out_lap = False
        self._lap_frac = 0.0
        self._delta = None
        if forget_best:
            self._best_profile = None
            self._best_profile_time = None

    def _track_lap(self, info: Dict[str, Any], speed: float) -> None:
        """Record the lap's (fraction, time) profile and update the live delta.

        Timed laps run start/finish line to start/finish line, so on a timed
        lap ``info["progress"]`` (s / L, 0 at the line) *is* the lap fraction.
        The delta is the running lap time minus the time the best lap took to
        reach the same fraction, read off that lap's own recorded profile.  A
        constant-pace reference (``best * fraction``) is wrong by seconds
        wherever a lap is not uniformly fast -- a car on the pace of its best
        lap showed -2.2 s after the slow chicane, because it had spent more than
        its "share" of the lap time there.

        The best profile is kept across episodes (watch.py runs many) and only
        forgotten when the track changes (:meth:`set_track`).
        """
        lap = int(_f(info.get("lap", 0)))
        lap_time = _f(info.get("lap_time", 0.0))
        frac = _f(info.get("progress", 0.0)) % 1.0
        out_lap = bool(info.get("out_lap", False))

        prev_lap, prev_time, prev_out = self._prev_lap, self._prev_lap_time, self._prev_out_lap
        self._prev_lap, self._prev_lap_time, self._prev_out_lap = lap, lap_time, out_lap

        # The timed lap drawn last frame has just been completed.  An out-lap
        # never qualifies, and a jump of two laps means a lap went unobserved.
        if prev_lap is not None and lap == prev_lap + 1 and not prev_out and self._lap_samples:
            done = _f(info.get("last_lap_time"), -1.0)
            if done <= 0.0:
                done = prev_time
            self._finish_lap(done)

        # A new lap, a new episode (lap counter or clock went backwards) or the
        # out-lap: whatever was being recorded is not a complete timed lap.
        if prev_lap is None or lap != prev_lap or out_lap or lap_time < prev_time - 1e-6:
            self._lap_samples = []

        if out_lap:
            # Untimed; the bar shows how far round to the line the car is.
            self._lap_frac = frac
            self._delta = None
            return

        # Accept only forward samples the car could physically have reached
        # since the last accepted one (the env caps its own progress the same
        # way).  That makes the profile monotonic and rejects both the wrap
        # sample at the line (0.999 read just as a lap starts) and the
        # far-away projection of a car that has left the circuit.
        last_frac, last_time = self._lap_samples[-1] if self._lap_samples else (0.0, 0.0)
        total = max(_f(getattr(self.track, "total_length", 1.0), 1.0), 1e-6)
        reach = (3.0 * max(speed, 5.0) * max(lap_time - last_time, 1.0 / 60.0) + 2.0) / total
        gain = frac - last_frac
        if 0.0 < gain <= reach:
            self._lap_samples.append((frac, lap_time))
            last_frac = frac
        # Reversing (or projection noise) holds the fraction where it was, so
        # the delta keeps growing with the clock -- which is the truth.
        self._lap_frac = last_frac

        self._delta = None
        if self._best_profile is not None:
            frac_ref, time_ref = self._best_profile
            self._delta = lap_time - float(np.interp(last_frac, frac_ref, time_ref))

    def _finish_lap(self, lap_time: float) -> None:
        """Close the recorded profile at the line; keep it if it is the best."""
        if lap_time <= 0.0:
            return
        if self._best_profile_time is not None and lap_time >= self._best_profile_time:
            return
        # Every timed lap starts at the line at t = 0 and ends there at
        # lap_time; the samples in between are strictly increasing in fraction.
        frac = np.array([0.0] + [s[0] for s in self._lap_samples] + [1.0], dtype=np.float64)
        times = np.array([0.0] + [s[1] for s in self._lap_samples] + [lap_time],
                         dtype=np.float64)
        self._best_profile = (frac, np.maximum.accumulate(times))
        self._best_profile_time = float(lap_time)

    # ------------------------------------------------------------------
    # panel widgets
    # ------------------------------------------------------------------
    def _fit_text(self, text: str, width: int, size: int, mono: bool = True,
                  min_size: int = 8) -> Tuple[str, int]:
        """Shrink ``text`` (then elide it) until it fits ``width`` pixels."""
        text = str(text)
        while size > min_size and self._font(size, mono=mono).size(text)[0] > width:
            size -= 1
        font = self._font(size, mono=mono)
        if font.size(text)[0] <= width:
            return text, size
        while len(text) > 1 and font.size(text + "...")[0] > width:
            text = text[:-1]
        return text.rstrip() + "...", size

    def _section(self, x: int, y: int, w: int, title: str) -> int:
        """Small-caps section header with a hairline rule; returns the new y."""
        rect = self._text(title.upper(), (x, y), size=11, color=COLORS["muted"],
                          bold=True, mono=False)
        line_y = y + 7
        pygame.draw.line(self.surface, COLORS["rule"],
                         (rect.right + 8, line_y), (x + w, line_y), 1)
        return y + 18

    def _bar(
        self, x: int, y: int, w: int, h: int, frac: float,
        color: Sequence[int], label: str, value: str, gap: int = 6,
    ) -> int:
        """Labelled 0..1 horizontal bar (throttle / brake / progress)."""
        self._text(label, (x, y), size=11, color=COLORS["muted"])
        self._text(value, (x + w, y), size=11, color=COLORS["text"], align="right")
        top = y + 13
        track_rect = pygame.Rect(x, top, w, h)
        pygame.draw.rect(self.surface, COLORS["panel_card"], track_rect, border_radius=2)
        frac = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
        if frac > 0.0:
            fill = pygame.Rect(x, top, max(2, int(w * frac)), h)
            pygame.draw.rect(self.surface, color, fill, border_radius=2)
        pygame.draw.rect(self.surface, COLORS["panel_edge"], track_rect, 1, border_radius=2)
        return top + h + gap

    def _centre_bar(
        self, x: int, y: int, w: int, h: int, value: float,
        color: Sequence[int], label: str, value_text: str, gap: int = 6,
    ) -> int:
        """Bidirectional bar: a positive ``value`` fills right of centre."""
        self._text(label, (x, y), size=11, color=COLORS["muted"])
        self._text(value_text, (x + w, y), size=11, color=COLORS["text"], align="right")
        top = y + 13
        track_rect = pygame.Rect(x, top, w, h)
        pygame.draw.rect(self.surface, COLORS["panel_card"], track_rect, border_radius=2)
        mid = x + w // 2
        value = -1.0 if value < -1.0 else (1.0 if value > 1.0 else value)
        span = int(abs(value) * (w // 2 - 1))
        if span > 0:
            rect = (pygame.Rect(mid, top, span, h) if value > 0
                    else pygame.Rect(mid - span, top, span, h))
            pygame.draw.rect(self.surface, color, rect, border_radius=2)
        pygame.draw.line(self.surface, COLORS["muted"], (mid, top - 2), (mid, top + h + 2), 1)
        pygame.draw.rect(self.surface, COLORS["panel_edge"], track_rect, 1, border_radius=2)
        return top + h + gap

    def _draw_compass(self, cx: int, cy: int, r: int, heading_deg: float) -> None:
        """Circle + cardinal ticks + needle.  North is world +y (map up)."""
        pygame.draw.circle(self.surface, COLORS["panel_card"], (cx, cy), r)
        pygame.draw.circle(self.surface, COLORS["panel_edge"], (cx, cy), r, 1)

        # minor ticks every 30 degrees
        for i in range(12):
            a = math.radians(i * 30.0)
            sa, ca = math.sin(a), math.cos(a)
            p0 = (cx + (r - 3) * sa, cy - (r - 3) * ca)
            p1 = (cx + (r - 6) * sa, cy - (r - 6) * ca)
            pygame.draw.line(self.surface, COLORS["dim"],
                             (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1)
        # cardinal ticks (the letters go on last, over the needle)
        for i in range(4):
            a = math.radians(i * 90.0)
            sa, ca = math.sin(a), math.cos(a)
            p0 = (cx + (r - 2) * sa, cy - (r - 2) * ca)
            p1 = (cx + (r - 9) * sa, cy - (r - 9) * ca)
            color = COLORS["muted"] if i else COLORS["accent"]
            pygame.draw.line(self.surface, color,
                             (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 2)

        # needle: world heading 0 = +x = east = screen right, +y = north = up
        h = math.radians(_f(heading_deg))
        dx, dy = math.cos(h), -math.sin(h)
        px, py = -dy, dx  # perpendicular
        tip = (cx + dx * (r - 10), cy + dy * (r - 10))
        left = (cx + px * 3.5 - dx * 3, cy + py * 3.5 - dy * 3)
        right = (cx - px * 3.5 - dx * 3, cy - py * 3.5 - dy * 3)
        tail = (cx - dx * (r * 0.42), cy - dy * (r * 0.42))
        pygame.draw.polygon(self.surface, COLORS["dim"],
                            [(int(tail[0]), int(tail[1])),
                             (int(left[0]), int(left[1])),
                             (int(right[0]), int(right[1]))])
        pygame.draw.polygon(self.surface, COLORS["red"],
                            [(int(tip[0]), int(tip[1])),
                             (int(left[0]), int(left[1])),
                             (int(right[0]), int(right[1]))])
        pygame.draw.circle(self.surface, COLORS["text"], (cx, cy), 3)
        pygame.draw.circle(self.surface, COLORS["panel_bg"], (cx, cy), 1)

        for i, letter in enumerate(("N", "E", "S", "W")):
            a = math.radians(i * 90.0)
            lx = cx + (r - 17) * math.sin(a)
            ly = cy - (r - 17) * math.cos(a)
            self._text(letter, (int(lx), int(ly - 6)), size=10,
                       color=COLORS["accent"] if i == 0 else COLORS["muted"],
                       align="center", mono=False)

    def _grip_limit_g(self, tel: Dict[str, Any], params: Dict[str, Any]) -> float:
        """Friction-circle radius in g, however much telemetry is available.

        The g-g circle and the printed LIMIT must agree, so both go through
        here: the telemetry value first, then mu*N/(m*g) from the raw force,
        then plain mu as the last resort (mu*1g is the no-downforce answer).
        """
        grip_g = _f(tel.get("grip_limit_g", 0.0))
        if grip_g > 0.0:
            return grip_g
        mass = max(_f(params.get("mass", self._base_params.get("mass", 1150.0)), 1150.0), 1e-6)
        grip_g = _f(tel.get("grip_limit", 0.0)) / (mass * G)
        if grip_g > 0.0:
            return grip_g
        return _f(params.get("friction_coefficient",
                             self._base_params.get("friction_coefficient", 1.1)), 1.1)

    def _draw_gg(self, rect: pygame.Rect, tel: Dict[str, Any], params: Dict[str, Any]) -> None:
        """Friction-circle scatter: the circle is the grip limit in g."""
        pygame.draw.rect(self.surface, COLORS["panel_card"], rect, border_radius=4)
        pygame.draw.rect(self.surface, COLORS["panel_edge"], rect, 1, border_radius=4)

        grip_g = self._grip_limit_g(tel, params)

        lat = _f(tel.get("lat_g", 0.0))
        lon = _f(tel.get("long_g", 0.0))
        span = max(grip_g * 1.18, abs(lat) * 1.1, abs(lon) * 1.1, 1.0)
        cx, cy = rect.centerx, rect.centery
        ppg = (min(rect.width, rect.height) * 0.5 - 10) / span

        # axes
        pygame.draw.line(self.surface, COLORS["rule"],
                         (rect.left + 6, cy), (rect.right - 6, cy), 1)
        pygame.draw.line(self.surface, COLORS["rule"],
                         (cx, rect.top + 6), (cx, rect.bottom - 6), 1)
        # 1 g reference then the live grip limit
        if span > 1.0:
            pygame.draw.circle(self.surface, COLORS["rule"], (cx, cy), int(ppg), 1)
        pygame.draw.circle(self.surface, COLORS["accent"], (cx, cy), max(3, int(grip_g * ppg)), 1)

        # history trail, oldest faintest
        n = len(self._gg_hist)
        for i, (hl, hg) in enumerate(self._gg_hist):
            t = (i + 1) / max(n, 1)
            color = _lerp_color(COLORS["panel_card"], COLORS["muted"], t)
            hx = int(cx - hl * ppg)  # +lat_g is a force to the left -> plot left
            hy = int(cy - hg * ppg)  # +long_g (accelerating) -> up
            pygame.draw.circle(self.surface, color, (hx, hy), 1 if t < 0.6 else 2)

        usage = _f(tel.get("grip_usage", 0.0))
        dot = _usage_color(usage)
        dx = int(cx - lat * ppg)
        dy = int(cy - lon * ppg)
        pygame.draw.circle(self.surface, dot, (dx, dy), 5)
        pygame.draw.circle(self.surface, COLORS["panel_bg"], (dx, dy), 5, 1)

        # axis hints
        self._text("ACC", (cx + 4, rect.top + 4), size=9, color=COLORS["dim"])
        self._text("BRK", (cx + 4, rect.bottom - 14), size=9, color=COLORS["dim"])
        self._text("L", (rect.left + 5, cy - 12), size=9, color=COLORS["dim"])
        self._text("R", (rect.right - 5, cy - 12), size=9, color=COLORS["dim"], align="right")

    # ------------------------------------------------------------------
    # panel sections
    # ------------------------------------------------------------------
    def _panel_header(self, x: int, y: int, w: int, info: Dict[str, Any],
                      extras: Dict[str, Any], tel: Dict[str, Any]) -> int:
        name = str(info.get("track_name", getattr(self.track, "name", "track")))
        self._text(name.upper().replace("_", " "), (x, y), size=20, bold=True, mono=False)
        subtitle = extras.get("subtitle") or extras.get("driver") or "TELEMETRY"
        self._text(str(subtitle)[:34], (x, y + 25), size=11, color=COLORS["muted"], mono=False)

        # status pills, right-aligned
        pills: List[Tuple[str, Tuple[int, int, int]]] = []
        if info.get("off_track"):
            pills.append(("OFF TRACK", COLORS["red"]))
        elif tel.get("slipping"):
            pills.append(("SLIP", COLORS["orange"]))
        if extras.get("paused"):
            pills.append(("PAUSED", COLORS["accent"]))
        px = x + w
        for text, color in pills:
            font = self._font(10, bold=True, mono=False)
            tw = font.size(text)[0]
            rect = pygame.Rect(px - tw - 12, y + 2, tw + 12, 16)
            pygame.draw.rect(self.surface, color, rect, border_radius=8)
            self._text(text, (rect.centerx, rect.top + 3), size=10,
                       color=COLORS["panel_bg"], bold=True, align="center", mono=False)
            px = rect.left - 6
        return y + 44

    def _panel_speed(self, x: int, y: int, w: int, tel: Dict[str, Any],
                     info: Dict[str, Any]) -> int:
        speed_ms = _f(tel.get("speed", info.get("speed", 0.0)))
        speed_kmh = _f(tel.get("speed_kmh", speed_ms * 3.6))
        heading = _f(tel.get("heading_deg", 0.0))

        # Everything here is sized from the panel width: the compass shrinks a
        # little on a narrow panel and the speed digits step down until digits
        # + unit clear it (render.panel_width 280 put "km/h" under the compass).
        compass_r = 34 if w >= 290 else 30
        compass_cx = x + w - compass_r - 2
        compass_cy = y + compass_r + 6

        unit_font = self._font(13)
        room = (compass_cx - compass_r - 8) - x
        size = 56
        while size > 36 and (self._font(size, bold=True).size("000.0")[0] + 4
                             + unit_font.size("km/h")[0]) > room:
            size -= 4
        big = self._font(size, bold=True)
        img = big.render(f"{speed_kmh:.1f}", True, COLORS["text"])
        self.surface.blit(img, (x - 2, y + 4))
        # "km/h" sits at a fixed x (the width of the widest speed) so that it
        # does not jitter sideways as digits come and go, on the digits' baseline.
        unit_y = y + 4 + big.get_ascent() - unit_font.get_ascent()
        self._text("km/h", (x + big.size("000.0")[0] + 4, unit_y), size=13,
                   color=COLORS["muted"])
        self._text(f"{speed_ms:.2f} m/s", (x, y + 62), size=13, color=COLORS["muted"])

        self._draw_compass(compass_cx, compass_cy, compass_r, heading)
        # The readout is a compass bearing (clockwise from north), so it agrees
        # with the N/E/S/W rose the needle is drawn against.
        bearing = _bearing(heading)
        card = _CARDINALS[int((bearing + 22.5) // 45.0) % 8]
        self._text(f"{bearing:05.1f}° {card}", (compass_cx, compass_cy + compass_r + 4),
                   size=12, color=COLORS["text"], align="center")

        yaw = _f(tel.get("yaw_rate_deg_s", 0.0))
        self._text(f"YAW {yaw:+6.1f} °/s", (x, y + 80), size=12, color=COLORS["muted"])
        return y + 98

    def _panel_inputs(self, x: int, y: int, w: int, tel: Dict[str, Any],
                      info: Dict[str, Any]) -> int:
        y = self._section(x, y, w, "driver inputs")
        action = info.get("action")
        steer = _f(tel.get("steer", 0.0))
        throttle = _f(tel.get("throttle", 0.0))
        brake = _f(tel.get("brake", 0.0))
        if action is not None and not tel:
            try:  # manual drive / a lean info dict: fall back to the raw action
                steer, throttle, brake = (float(action[0]), float(action[1]), float(action[2]))
            except (TypeError, IndexError, ValueError):
                pass
        steer_deg = _f(tel.get("steer_angle_deg", 0.0))

        y = self._bar(x, y, w, 12, throttle, COLORS["green"], "THROTTLE",
                      f"{throttle * 100:3.0f}%", gap=4)
        y = self._bar(x, y, w, 12, brake, COLORS["red"], "BRAKE",
                      f"{brake * 100:3.0f}%", gap=4)
        # +steer is a LEFT (counter-clockwise) turn, so the bar has to grow to
        # the left of centre for it and read like the wheel itself; the value
        # says L/R instead of a sign nobody can remember.
        side = "L" if steer_deg > 0.05 else ("R" if steer_deg < -0.05 else " ")
        y = self._centre_bar(x, y, w, 12, -steer, COLORS["accent"], "STEER",
                             f"{side} {abs(steer_deg):4.1f}°", gap=4)
        return y + 4

    def _panel_timing(self, x: int, y: int, w: int, info: Dict[str, Any]) -> int:
        y = self._section(x, y, w, "lap timing")
        lap = int(_f(info.get("lap", 0)))
        lap_time = _f(info.get("lap_time", 0.0))
        out_lap = bool(info.get("out_lap", False))

        def _positive(value: Any) -> Optional[float]:
            out = None if value is None else _f(value, -1.0)
            return out if out is not None and out > 0.0 else None

        # BEST is the delta's reference: the fastest lap this renderer has seen
        # (it outlives episodes), or the env's own best if that is faster --
        # e.g. a lap completed while nothing was drawing.
        best_f = _positive(info.get("best_lap_time"))
        if self._best_profile_time is not None:
            best_f = self._best_profile_time if best_f is None else min(best_f,
                                                                         self._best_profile_time)
        last_f = _positive(info.get("last_lap_time"))
        # The live delta and lap fraction are maintained by _track_lap().
        delta = self._delta
        frac = self._lap_frac

        big = self._font(30, bold=True)
        img = big.render(_fmt_time(lap_time, "0:00.000"), True,
                         COLORS["muted"] if out_lap else COLORS["text"])
        self.surface.blit(img, (x, y))
        if out_lap:
            laps_text, laps_color = "OUT LAP", COLORS["yellow"]
        elif self.laps_to_finish > 0:
            laps_text = f"LAP {min(lap + 1, self.laps_to_finish)}/{self.laps_to_finish}"
            laps_color = COLORS["muted"]
        else:  # free practice: no target, so no "n/N"
            laps_text, laps_color = f"LAP {lap + 1}", COLORS["muted"]
        self._text(laps_text, (x + w, y + 6), size=13, color=laps_color, align="right",
                   bold=out_lap)
        y += 34

        # Two columns, each half the panel: label on the left of its column,
        # value right-aligned to the column's edge.  Derived from w so a
        # 280 px panel does not clip the times and a 420 px one stays aligned.
        col_w = w // 2
        c0, c1 = x, x + col_w
        r0, r1 = x + col_w - 10, x + w
        self._text("BEST", (c0, y), size=11, color=COLORS["muted"])
        self._text(_fmt_time(best_f), (r0, y), size=13, align="right",
                   color=COLORS["purple"] if best_f else COLORS["dim"])
        self._text("LAST", (c1, y), size=11, color=COLORS["muted"])
        self._text(_fmt_time(last_f), (r1, y), size=13, align="right",
                   color=COLORS["text"] if last_f else COLORS["dim"])
        y += 18

        self._text("DELTA", (c0, y), size=11, color=COLORS["muted"])
        if delta is None:
            self._text(_fmt_delta(None), (r0, y), size=13, color=COLORS["dim"], align="right")
        else:
            color = COLORS["green"] if delta <= 0.0 else COLORS["red"]
            self._text(_fmt_delta(delta), (r0, y), size=13, color=color, bold=True,
                       align="right")
        cp = int(_f(info.get("next_checkpoint", 0)))
        n_cp = int(getattr(self.track, "n_checkpoints", 0) or 0)
        self._text("CP", (c1, y), size=11, color=COLORS["muted"])
        self._text(f"{cp:d}/{n_cp:d}", (r1, y), size=13, color=COLORS["text"], align="right")
        y += 20

        label = "OUT LAP - TO THE LINE" if out_lap else "LAP PROGRESS"
        y = self._bar(x, y, w, 8, frac, COLORS["yellow"] if out_lap else COLORS["accent"],
                      label, f"{frac * 100:3.0f}%")
        return y + 4

    def _panel_grip(self, x: int, y: int, w: int, tel: Dict[str, Any],
                    params: Dict[str, Any]) -> int:
        y = self._section(x, y, w, "grip / g-g")
        size = max(96, min(116, w - 130))
        rect = pygame.Rect(x, y, size, size)
        self._draw_gg(rect, tel, params)

        lat = _f(tel.get("lat_g", 0.0))
        lon = _f(tel.get("long_g", 0.0))
        usage = _f(tel.get("grip_usage", 0.0))
        grip_g = self._grip_limit_g(tel, params)

        tx = rect.right + 14
        tw = x + w - tx
        rows = (
            ("LAT", f"{lat:+5.2f} g", COLORS["text"]),
            ("LONG", f"{lon:+5.2f} g", COLORS["text"]),
            ("LIMIT", f"{grip_g:5.2f} g", COLORS["accent"]),
            ("DOWNF", f"{_f(tel.get('downforce', 0.0)) / 1000.0:5.2f} kN", COLORS["muted"]),
            ("DRAG", f"{_f(tel.get('drag_force', 0.0)) / 1000.0:5.2f} kN", COLORS["muted"]),
            ("POWER", f"{_f(tel.get('power_bhp', 0.0)):5.0f} hp", COLORS["muted"]),
        )
        ry = y
        for label, value, color in rows:
            self._text(label, (tx, ry), size=11, color=COLORS["muted"])
            self._text(value, (x + w, ry), size=12, color=color, align="right")
            ry += 16
        ry = self._bar(tx, ry, tw, 8, min(usage, 1.0), _usage_color(usage),
                       "GRIP USED", f"{usage * 100:3.0f}%", gap=0)
        # The readout column can run past the bottom of the g-g card, so the
        # next section starts below whichever of the two is lower.
        return max(rect.bottom, ry) + 8

    def _panel_params(self, x: int, y: int, w: int, info: Dict[str, Any]) -> int:
        y = self._section(x, y, w, "physics in effect")
        params = info.get("params")
        if not isinstance(params, dict):
            params = self._base_params
        cells = (
            ("BHP", "bhp", "{:.0f}"),
            ("MASS", "mass", "{:.0f}"),
            ("Cd", "drag_coefficient", "{:.3f}"),
            ("Cl", "lift_coefficient", "{:+.3f}"),
            ("mu", "friction_coefficient", "{:.3f}"),
            ("ACCEL", "max_acceleration", "{:.1f}"),
        )
        col_w = w // 2
        for i, (label, key, fmt) in enumerate(cells):
            cx = x + (i % 2) * col_w
            cy = y + (i // 2) * 18
            value = params.get(key, self._base_params.get(key))
            base = self._base_params.get(key)
            changed = (
                value is not None and base is not None
                and abs(_f(value) - _f(base)) > 1e-9 * max(1.0, abs(_f(base)))
            )
            color = COLORS["yellow"] if changed else COLORS["text"]
            self._text(label, (cx, cy), size=11, color=COLORS["muted"])
            text = "--" if value is None else fmt.format(_f(value))
            self._text(text, (cx + col_w - 12, cy), size=12, color=color, align="right")
        return y + 3 * 18 + 6

    def _chip(self, text: str, pos: Tuple[int, int], size: int = 10,
              color: Sequence[int] = COLORS["dim"], align: str = "left") -> None:
        """Small label on an opaque background, for text drawn over a plot."""
        font = self._font(size)
        img = font.render(str(text), True, tuple(color))
        rect = img.get_rect()
        if align == "right":
            rect.topright = pos
        else:
            rect.topleft = pos
        pygame.draw.rect(self.surface, COLORS["panel_card"], rect.inflate(5, 2))
        self.surface.blit(img, rect)

    def _panel_trace(self, x: int, y: int, w: int, height: int) -> int:
        """Rolling speed trace, filling whatever vertical space is left over."""
        y = self._section(x, y, w, "speed trace")
        rect = pygame.Rect(x, y, w, height)
        pygame.draw.rect(self.surface, COLORS["panel_card"], rect, border_radius=4)
        values = list(self._speed_hist)
        if len(values) >= 2:
            vmax = max(max(values), 5.0) * 1.08
            n = len(values)
            step = w / (n - 1)
            pts = [
                (rect.left + i * step, rect.bottom - 2 - (v / vmax) * (height - 6))
                for i, v in enumerate(values)
            ]
            fill = [(rect.left, rect.bottom - 1)] + pts + [(pts[-1][0], rect.bottom - 1)]
            pygame.draw.polygon(self.surface, (26, 44, 68), [(int(a), int(b)) for a, b in fill])
            pygame.draw.aalines(self.surface, COLORS["accent"], False,
                                [(int(a), int(b)) for a, b in pts])
            pygame.draw.rect(self.surface, COLORS["panel_edge"], rect, 1, border_radius=4)
            # Chips last, so the labels stay readable where the trace (or the
            # card border) would otherwise run through them.
            self._chip(f"{vmax * 3.6:.0f} km/h", (rect.right - 10, rect.top + 4), align="right")
            # One sample per draw(), and draws happen at sample_hz, not render.fps.
            self._chip(f"{n / max(self.sample_hz, 1e-6):.1f} s", (rect.left + 9, rect.bottom - 15))
        else:
            pygame.draw.rect(self.surface, COLORS["panel_edge"], rect, 1, border_radius=4)
        return rect.bottom + 8

    def _panel_footer(self, x: int, y: int, w: int, extras: Dict[str, Any],
                      info: Dict[str, Any]) -> None:
        total_m = _f(info.get("total_progress_m", 0.0))
        lateral = _f(info.get("lateral_offset", 0.0))
        self._text(f"DIST {total_m:8.1f} m", (x, y - 34), size=11, color=COLORS["muted"])
        self._text(f"LATERAL {lateral:+5.2f} m", (x + w, y - 34), size=11,
                   color=COLORS["muted"], align="right")
        keys = extras.get("keys_help", "ESC quit   R reset   L lidar   C camera")
        text, size = self._fit_text(str(keys), w, 10, mono=False)
        self._text(text, (x, y - 14), size=size, color=COLORS["dim"], mono=False)

    def _draw_panel(self, tel: Dict[str, Any], info: Dict[str, Any],
                    extras: Dict[str, Any]) -> None:
        """The whole sidebar, laid out as a top-to-bottom flow."""
        p = self.panel_rect
        pygame.draw.rect(self.surface, COLORS["panel_bg"], p)
        pygame.draw.line(self.surface, COLORS["panel_edge"],
                         (p.left, p.top), (p.left, p.bottom), 1)
        pad = 14
        x = p.left + pad
        w = p.width - 2 * pad
        y = p.top + pad

        params = info.get("params") if isinstance(info.get("params"), dict) else self._base_params
        y = self._panel_header(x, y, w, info, extras, tel)

        # Top-to-bottom flow with a hard floor at the footer.  A section that
        # would not fit is dropped rather than drawn over the one below it, so a
        # short window (render.height 420) degrades instead of scribbling.
        floor = p.bottom - pad - 42
        sections = (
            (_SECTION_H["speed"], lambda yy: self._panel_speed(x, yy, w, tel, info)),
            (_SECTION_H["inputs"], lambda yy: self._panel_inputs(x, yy, w, tel, info)),
            (_SECTION_H["timing"], lambda yy: self._panel_timing(x, yy, w, info)),
            (_SECTION_H["grip"], lambda yy: self._panel_grip(x, yy, w, tel, params)),
            (_SECTION_H["params"], lambda yy: self._panel_params(x, yy, w, info)),
        )
        for height, draw_section in sections:
            if y + height > floor:
                break
            y = draw_section(y)

        lines = extras.get("lines") or []
        if lines and y + 15 * len(lines) <= floor:
            for i, line in enumerate(lines):
                text, size = self._fit_text(str(line), w, 12, min_size=10)
                self._text(text, (x, y + i * 15), size=size, color=COLORS["muted"])
            y += 15 * len(lines) + 4
        # Whatever is left between here and the footer becomes the speed trace.
        # Caller lines win the space when there is not enough for both.
        spare = (p.bottom - pad - 42) - y
        if spare >= 40:
            self._panel_trace(x, y, w, int(min(max(spare - 20, 30), 60)))
        self._panel_footer(x, p.bottom - pad, w, extras, info)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    @staticmethod
    def _pose(car_state: Any) -> Tuple[float, float, float, float]:
        """``(x, y, heading, speed)`` from a CarState or any 4+ element sequence."""
        if car_state is None:
            return 0.0, 0.0, 0.0, 0.0
        if hasattr(car_state, "x") and hasattr(car_state, "y"):
            return (
                _f(getattr(car_state, "x", 0.0)),
                _f(getattr(car_state, "y", 0.0)),
                _f(getattr(car_state, "heading", 0.0)),
                _f(getattr(car_state, "speed", 0.0)),
            )
        try:
            seq = list(car_state)
            return (
                _f(seq[0]), _f(seq[1]),
                _f(seq[2]) if len(seq) > 2 else 0.0,
                _f(seq[3]) if len(seq) > 3 else 0.0,
            )
        except (TypeError, IndexError):
            return 0.0, 0.0, 0.0, 0.0

    def draw(
        self,
        car_state: Any,
        telemetry: Optional[Dict[str, Any]] = None,
        info: Optional[Dict[str, Any]] = None,
        extras: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Render one frame: map, car, trail, lidar and the stats panel.

        Every dict is optional and may be missing any key -- the renderer is fed
        by the gym env, the manual-drive loop and the watch script, which all
        supply different subsets.
        """
        tel: Dict[str, Any] = telemetry if isinstance(telemetry, dict) else {}
        inf: Dict[str, Any] = info if isinstance(info, dict) else {}
        ex: Dict[str, Any] = extras if isinstance(extras, dict) else {}

        x, y, heading, _speed = self._pose(car_state)

        # A teleport (reset / lap restart) must not draw a streak across the map.
        if self._last_pos is not None:
            if math.hypot(x - self._last_pos[0], y - self._last_pos[1]) > 12.0:
                self._trail.clear()
        if ex.get("reset_trail"):
            self._trail.clear()
            self._gg_hist.clear()
            self._speed_hist.clear()
            self._reset_lap_tracking()  # a restart; the best lap survives it
        self._last_pos = (x, y)
        if self.trail_length:
            self._trail.append((x, y))
        self._gg_hist.append((_f(tel.get("lat_g", 0.0)), _f(tel.get("long_g", 0.0))))
        speed = max(_f(tel.get("speed", inf.get("speed", _speed))), 0.0)
        self._speed_hist.append(speed)
        self._track_lap(inf, speed)

        self._update_transform(x, y)

        self.surface.fill(COLORS["panel_bg"])
        self.surface.set_clip(self.map_rect)
        self.surface.blit(self._bg_surface(), self.map_rect.topleft)

        fx = self._fx
        fx.fill((0, 0, 0, 0))
        self._draw_trail(fx)
        if self.show_lidar:
            self._draw_lidar(fx, x, y, heading, ex.get("lidar"))
        self._draw_car(fx, x, y, heading,
                       _f(tel.get("steer_angle_deg", 0.0)), bool(inf.get("off_track", False)))
        self.surface.blit(fx, self.map_rect.topleft)

        target = ex.get("target")
        if target is not None:  # e.g. the pure-pursuit aim point
            tp = self._pt(_f(target[0]), _f(target[1]))
            pygame.draw.circle(self.surface, COLORS["yellow"], (int(tp[0]), int(tp[1])), 4, 1)

        self._draw_map_overlay(inf, ex)
        self.surface.set_clip(None)

        self._draw_panel(tel, inf, ex)

        self.frames += 1
        if not self.headless and pygame.display.get_init():
            pygame.display.flip()

    def poll_events(self) -> Dict[str, Any]:
        """Pump the event queue and report the edge-triggered commands.

        Returns ``{"quit", "reset", "pause", "toggle_lidar", "camera",
        "next_track", "keys"}``.  ``keys`` is pygame's held-key sequence (or an
        empty tuple when there is no display), which is what manual driving
        reads for analogue-ish throttle/steer.
        """
        out: Dict[str, Any] = {
            "quit": False, "reset": False, "pause": False,
            "toggle_lidar": False, "camera": False, "next_track": False,
            "keys": (),
        }
        if not pygame.display.get_init():
            return out
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                out["quit"] = True
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    out["quit"] = True
                elif event.key == pygame.K_r:
                    out["reset"] = True
                elif event.key == pygame.K_p:
                    out["pause"] = True
                elif event.key == pygame.K_l:
                    self.show_lidar = not self.show_lidar
                    out["toggle_lidar"] = True
                elif event.key == pygame.K_c:
                    self.follow_car = not self.follow_car
                    self._bg_key = None  # the transform changed
                    out["camera"] = True
                elif event.key == pygame.K_TAB:
                    out["next_track"] = True
        try:
            out["keys"] = pygame.key.get_pressed()
        except pygame.error:  # pragma: no cover - display died under us
            out["keys"] = ()
        return out

    def tick(self, fps: Optional[float] = None) -> float:
        """Sleep to hold ``fps`` (default ``render.fps``); returns dt in seconds.

        ``fps`` may be fractional: watch.py ticks at the env step rate,
        ``1 / (sim.dt * frame_skip)``, which need not be a whole number.
        """
        target = float(fps) if fps else float(self.fps)
        return self._clock.tick(max(1.0, target)) / 1000.0

    def frame(self) -> np.ndarray:
        """The current surface as an ``(H, W, 3)`` uint8 RGB array."""
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def save_png(self, path: Any) -> None:
        """Write the current frame to a PNG (used by the verification scripts)."""
        pygame.image.save(self.surface, str(path))

    @property
    def fps_actual(self) -> float:
        """Frames per second measured by the internal clock."""
        return float(self._clock.get_fps())

    def close(self) -> None:
        """Tear the window down; safe to call twice."""
        try:
            if pygame.display.get_init():
                pygame.display.quit()
        except Exception:  # pragma: no cover
            pass
        self._bg = None
        self._bg_key = None
