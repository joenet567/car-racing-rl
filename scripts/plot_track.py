"""Render every shipped track to a PNG for a quick visual check.

    python car_racing/scripts/plot_track.py
    python car_racing/scripts/plot_track.py --tracks oval grand_prix --out /tmp/pics
    python -m car_racing.scripts.plot_track --resample_spacing 1.0

matplotlib is used when it happens to be installed; it is *not* a dependency of
this project, so the pygame path below is the one that normally runs.  Both draw
the same thing: the asphalt ribbon between the two boundaries, a dashed
centreline, the checkpoint gates, a highlighted start gate and a car-shaped
arrow at the start pose, with the track statistics printed along the top.

No window is ever opened - pygame draws onto an off-screen ``Surface`` with the
dummy video driver, so this works over SSH and in CI.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):  # pragma: no cover - only on the script path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from car_racing.config import PACKAGE_DIR, build_arg_parser, config_from_args, get_path  # noqa: E402
from car_racing.env import Track  # noqa: E402

DEFAULT_OUT = PACKAGE_DIR / "tracks" / "previews"

# A dark palette so the asphalt reads as asphalt and the gates stay visible.
BG = (16, 20, 24)
ASPHALT = (58, 63, 69)
EDGE = (226, 232, 238)
CENTRE = (120, 132, 144)
GATE = (70, 150, 200)
START = (235, 90, 80)
TEXT = (226, 232, 238)
SUBTEXT = (150, 160, 170)
CAR = (250, 205, 70)


# --------------------------------------------------------------------------
# world -> image transform
# --------------------------------------------------------------------------


class View:
    """Fit ``track.bounds`` into an image, flipping the y axis."""

    def __init__(self, track: Track, width: int, height: int, margin: int, header: int) -> None:
        min_x, min_y, max_x, max_y = track.bounds
        span_x = max(float(max_x - min_x), 1e-6)
        span_y = max(float(max_y - min_y), 1e-6)
        usable_w = max(width - 2 * margin, 10)
        usable_h = max(height - 2 * margin - header, 10)
        self.scale = min(usable_w / span_x, usable_h / span_y)
        # centre the drawing inside the usable area
        self.off_x = margin + 0.5 * (usable_w - span_x * self.scale)
        self.off_y = margin + header + 0.5 * (usable_h - span_y * self.scale)
        self.min_x = float(min_x)
        self.max_y = float(max_y)

    def __call__(self, points: Any) -> np.ndarray:
        """Map world (N, 2) metres to image (N, 2) pixels."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        out = np.empty_like(pts)
        out[:, 0] = self.off_x + (pts[:, 0] - self.min_x) * self.scale
        out[:, 1] = self.off_y + (self.max_y - pts[:, 1]) * self.scale
        return out


def _polygon_area(points: np.ndarray) -> float:
    """Unsigned shoelace area of a closed polyline (metres squared)."""
    x = np.asarray(points, dtype=np.float64)[:, 0]
    y = np.asarray(points, dtype=np.float64)[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def ribbon_polygons(track: Track) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(enclosing, enclosed)`` boundary polygons.

    ``Track.inner``/``Track.outer`` are named for the *driver's* right and left,
    not for geometry: the left normal of a counter-clockwise loop points at the
    infield, so on these circuits ``track.outer`` is the smaller polygon.  The
    ribbon is filled by painting the bigger one and punching the smaller one
    back out, so it has to be decided by area rather than by name.
    """
    if _polygon_area(track.outer) >= _polygon_area(track.inner):
        return track.outer, track.inner
    return track.inner, track.outer


def _stats_lines(track: Track) -> List[str]:
    """The two text lines drawn above the map."""
    return [
        f"{track.name}   {track.total_length:.1f} m   width {track.width:.1f} m   "
        f"{track.n_checkpoints} checkpoints   min radius {track.min_radius:.1f} m   "
        f"{len(track.centerline)} centreline points",
        track.description or "",
    ]


def wrap_to_width(text: str, fits: Callable[[str], bool]) -> List[str]:
    """Greedy word wrap: each line takes as many words as ``fits`` accepts.

    ``fits`` measures with the real font of the backend doing the drawing, so
    the lines end where the image does rather than at a guessed character
    count.  The track descriptions run to ~250 characters - three times what
    fits on one line of a 1400 px image.
    """
    lines: List[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}" if current else word
        if current and not fits(trial):
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


# --------------------------------------------------------------------------
# pygame backend (the one that runs when matplotlib is absent)
# --------------------------------------------------------------------------


def render_pygame(
    track: Track,
    path: Path,
    width: int = 1400,
    height: int = 900,
    show_checkpoints: bool = True,
) -> Path:
    """Draw ``track`` onto an off-screen surface and save it as a PNG."""
    # Never open a window: the dummy driver keeps this headless-safe.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame

    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()

    def _font(size: int):
        try:
            font = pygame.font.SysFont("consolas", size)
        except Exception:  # pragma: no cover - font subsystem oddities
            font = None
        return font or pygame.font.Font(None, size)

    title_font = _font(24)
    sub_font = _font(17)

    def _fit(font, text: str, max_w: int) -> str:
        """Ellipsise ``text`` so it stops before the right-hand margin."""
        if font.size(text)[0] <= max_w:
            return text
        while text and font.size(text + "...")[0] > max_w:
            text = text[:-1]
        return text.rstrip() + "..."

    # The header grows with the wrapped description so the map never sits
    # under the text.
    margin, line_h = 40, 20
    max_text_w = width - 2 * margin
    lines = _stats_lines(track)
    desc_lines = wrap_to_width(lines[1], lambda s: sub_font.size(s)[0] <= max_text_w)
    header = 48 + line_h * max(len(desc_lines), 1)
    view = View(track, width, height, margin, header)
    surface = pygame.Surface((width, height))
    surface.fill(BG)

    enclosing, enclosed = ribbon_polygons(track)
    outer = view(enclosing)
    inner = view(enclosed)
    outer_i = [(int(round(x)), int(round(y))) for x, y in outer]
    inner_i = [(int(round(x)), int(round(y))) for x, y in inner]

    # The ribbon: fill the enclosing boundary, then punch the enclosed one
    # back out with the background colour.
    pygame.draw.polygon(surface, ASPHALT, outer_i)
    pygame.draw.polygon(surface, BG, inner_i)

    # Dashed centreline: every other resampled segment.
    centre = view(track.centerline)
    for i in range(0, len(centre) - 1, 2):
        pygame.draw.line(
            surface,
            CENTRE,
            (centre[i][0], centre[i][1]),
            (centre[i + 1][0], centre[i + 1][1]),
            1,
        )

    if show_checkpoints:
        for k, gate in enumerate(track.checkpoint_gates):
            pts = view(gate)
            colour = START if k == 0 else GATE
            pygame.draw.line(surface, colour, tuple(pts[0]), tuple(pts[1]), 3 if k == 0 else 1)

    pygame.draw.aalines(surface, EDGE, True, [tuple(p) for p in outer])
    pygame.draw.aalines(surface, EDGE, True, [tuple(p) for p in inner])

    # Start pose as a little arrow pointing the way the car will go.
    sx, sy, heading = track.start_pose()
    nose = np.array([sx + 9.0 * math.cos(heading), sy + 9.0 * math.sin(heading)])
    left = np.array(
        [
            sx + 4.0 * math.cos(heading + 2.4),
            sy + 4.0 * math.sin(heading + 2.4),
        ]
    )
    right = np.array(
        [
            sx + 4.0 * math.cos(heading - 2.4),
            sy + 4.0 * math.sin(heading - 2.4),
        ]
    )
    tri = view(np.stack([nose, left, right]))
    pygame.draw.polygon(surface, CAR, [(int(x), int(y)) for x, y in tri])

    # Text.  The stats line is ellipsised (it is one fact per field and only
    # overflows at silly image widths); the description is wrapped in full.
    surface.blit(title_font.render(_fit(title_font, lines[0], max_text_w), True, TEXT), (margin, 18))
    for i, text in enumerate(desc_lines):
        surface.blit(sub_font.render(text, True, SUBTEXT), (margin, 44 + line_h * i))
    scale_txt = f"{view.scale:.2f} px/m"
    surface.blit(sub_font.render(scale_txt, True, SUBTEXT), (margin, height - margin + 6))

    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    return path


# --------------------------------------------------------------------------
# matplotlib backend (used only when it is importable)
# --------------------------------------------------------------------------


def render_matplotlib(
    track: Track,
    path: Path,
    width: int = 1400,
    height: int = 900,
    show_checkpoints: bool = True,
    dpi: int = 100,
) -> Path:
    """Same picture through matplotlib.  Raises ImportError when it is absent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(np.array(BG) / 255.0)
    ax.set_facecolor(np.array(BG) / 255.0)

    enclosing, enclosed = ribbon_polygons(track)
    # One polygon that walks the enclosing boundary forwards and the enclosed
    # one backwards: matplotlib's even-odd-free default fill leaves the hole.
    ring = np.vstack([enclosing, enclosing[:1], enclosed[::-1], enclosed[-1:]])
    ax.add_patch(MplPolygon(ring, closed=True, facecolor=np.array(ASPHALT) / 255.0, edgecolor="none"))
    for edge in (track.outer, track.inner):
        loop = np.vstack([edge, edge[:1]])
        ax.plot(loop[:, 0], loop[:, 1], color=np.array(EDGE) / 255.0, lw=1.2)
    centre = np.vstack([track.centerline, track.centerline[:1]])
    ax.plot(centre[:, 0], centre[:, 1], color=np.array(CENTRE) / 255.0, lw=0.8, ls="--")

    if show_checkpoints:
        for k, gate in enumerate(track.checkpoint_gates):
            colour = np.array(START if k == 0 else GATE) / 255.0
            ax.plot(gate[:, 0], gate[:, 1], color=colour, lw=2.0 if k == 0 else 0.8)

    sx, sy, heading = track.start_pose()
    ax.arrow(
        sx,
        sy,
        9.0 * math.cos(heading),
        9.0 * math.sin(heading),
        width=1.5,
        color=np.array(CAR) / 255.0,
        length_includes_head=True,
    )

    # A single-line title wider than the figure is simply cut off at both edges
    # (the grand_prix description is ~250 characters), so the description is
    # wrapped to the figure width as measured by the renderer that will draw
    # it.  tight_layout then makes room for however many lines that takes.
    title_size = 10
    renderer = fig.canvas.get_renderer()
    max_text_px = 0.94 * fig.bbox.width

    def _fits(text: str) -> bool:
        probe = fig.text(0.0, 0.0, text, fontsize=title_size)
        try:
            return probe.get_window_extent(renderer=renderer).width <= max_text_px
        finally:
            probe.remove()

    lines = _stats_lines(track)
    title = "\n".join([lines[0], *wrap_to_width(lines[1], _fits)])
    ax.set_title(title, color=np.array(TEXT) / 255.0, fontsize=title_size, linespacing=1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def render_track(
    track: Track,
    path: Path,
    backend: str = "auto",
    width: int = 1400,
    height: int = 900,
    show_checkpoints: bool = True,
    dpi: int = 100,
) -> Tuple[Path, str]:
    """Render with the requested backend; ``auto`` prefers matplotlib if present."""
    if backend in ("auto", "matplotlib"):
        try:
            return (
                render_matplotlib(track, path, width, height, show_checkpoints, dpi),
                "matplotlib",
            )
        except ImportError:
            if backend == "matplotlib":
                raise
    return render_pygame(track, path, width, height, show_checkpoints), "pygame"


def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the plotting flags."""
    parser = build_arg_parser("render the shipped tracks to PNG files")
    group = parser.add_argument_group("plotting")
    group.add_argument(
        "--tracks",
        nargs="*",
        default=None,
        metavar="NAME",
        help="tracks to render (default: every JSON in car_racing/tracks)",
    )
    group.add_argument("--out", default=str(DEFAULT_OUT), metavar="DIR", help="output directory")
    group.add_argument(
        "--backend",
        choices=("auto", "pygame", "matplotlib"),
        default="auto",
        help="auto uses matplotlib when it is installed, else pygame",
    )
    group.add_argument("--image-width", type=int, default=1400, metavar="PX")
    group.add_argument("--image-height", type=int, default=900, metavar="PX")
    group.add_argument("--dpi", type=int, default=100, metavar="N", help="matplotlib only")
    group.add_argument(
        "--no-checkpoints", dest="show_checkpoints", action="store_false", help="hide the gate markers"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point.  Returns 0 when every requested track was rendered."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    names = list(args.tracks) if args.tracks else Track.available()
    if not names:
        print("[error] no tracks found in car_racing/tracks", file=sys.stderr)
        return 2

    spacing = float(get_path(cfg, "track.resample_spacing", 2.0) or 2.0)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for name in names:
        try:
            track = Track.load(name, resample_spacing=spacing)
            path, backend = render_track(
                track,
                out_dir / f"{Path(str(name)).stem}.png",
                backend=args.backend,
                width=int(args.image_width),
                height=int(args.image_height),
                show_checkpoints=bool(args.show_checkpoints),
                dpi=int(args.dpi),
            )
            size_kb = path.stat().st_size / 1024.0
            print(f"  {track.summary()}")
            print(f"    -> {path}  ({size_kb:.0f} kB, {backend})")
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            failures += 1
            print(f"  [error] {name}: {type(exc).__name__}: {exc}", file=sys.stderr)

    rendered = len(names) - failures
    print(f"\n{rendered}/{len(names)} tracks rendered into {out_dir}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
