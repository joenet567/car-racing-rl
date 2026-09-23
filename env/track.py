"""Track geometry for the car_racing project.

A :class:`Track` turns a handful of coarse centreline waypoints (the JSON files
in ``car_racing/tracks/``) into everything the simulation and the renderer need:

* a smooth, uniformly resampled, closed centreline (periodic centripetal
  Catmull-Rom spline),
* unit tangents and left-normals, per-point track width, cumulative arclength,
* the inner (right) and outer (left) edge polylines,
* evenly spaced checkpoints with gate endpoints on the edges,
* fast queries: :meth:`Track.project`, :meth:`Track.raycast`,
  :meth:`Track.is_on_track`, :meth:`Track.progress_delta`.

Conventions used throughout (they are load-bearing -- other modules rely on them):

* The centreline is ordered **counter-clockwise** (positive signed area).  The
  constructor reverses the waypoints if they were given clockwise.
* ``normals`` are **left** normals: rotating the unit tangent by +90 degrees,
  i.e. ``n = (-t_y, t_x)``.  A positive lateral offset therefore means "left of
  the direction of travel".
* ``outer = centerline + normals * width/2`` is the **left** edge and
  ``inner = centerline - normals * width/2`` the **right** edge -- those two
  formulas are the binding definition.  Note that on a counter-clockwise loop
  the left-hand side is the geometric *inside* of the circuit, so the names are
  "left/right of the driver", not "inside/outside of the loop".
* Angles are radians, distances metres, arrays ``float64``.

Everything expensive (segment arrays, the lidar broad-phase grid) is precomputed
in ``__init__`` because :meth:`project` and :meth:`raycast` run every simulation
step in every subprocess.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..config import TRACKS_DIR

__all__ = ["Track"]

_EPS = 1e-12
ArrayLike = Union[float, Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------


def _as_xy(points: Any) -> np.ndarray:
    """Coerce a sequence of points into a contiguous ``(n, 2)`` float64 array."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected an (n, 2) array of points, got shape {arr.shape}")
    if len(arr) < 3:
        raise ValueError("a closed track needs at least 3 waypoints")
    return np.ascontiguousarray(arr)


def _signed_area(points: np.ndarray) -> float:
    """Shoelace area of a closed polygon; positive means counter-clockwise."""
    x, y = points[:, 0], points[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    return 0.5 * float(np.sum(x * yn - xn * y))


def _drop_duplicates(points: np.ndarray, widths: np.ndarray, tol: float = 1e-9):
    """Remove consecutive duplicate waypoints (they break the spline knots)."""
    keep = [0]
    for i in range(1, len(points)):
        if np.hypot(*(points[i] - points[keep[-1]])) > tol:
            keep.append(i)
    # the loop closes, so the last point must also differ from the first
    if len(keep) > 3 and np.hypot(*(points[keep[-1]] - points[keep[0]])) <= tol:
        keep.pop()
    idx = np.asarray(keep, dtype=int)
    return points[idx], widths[idx], idx


def _catmull_rom_closed(
    points: np.ndarray,
    widths: np.ndarray,
    step: float,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Densely sample a closed centripetal Catmull-Rom spline through ``points``.

    ``alpha=0.5`` (centripetal) is used rather than the uniform variant because
    it provably produces no cusps or self-intersections inside a segment, which
    is exactly the "boundaries must stay clean" requirement for a race track.
    Returns ``(fine_points, fine_widths)``; the first sample is ``points[0]`` and
    the loop is *not* closed (the last sample stops short of ``points[0]``).
    """
    n = len(points)
    out_p: List[np.ndarray] = []
    out_w: List[np.ndarray] = []
    for i in range(n):
        p0 = points[i - 1]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]
        w1 = widths[i]
        w2 = widths[(i + 1) % n]

        # knot spacing ~ chord length ** alpha
        t0 = 0.0
        t1 = t0 + max(float(np.hypot(*(p1 - p0))) ** alpha, _EPS)
        t2 = t1 + max(float(np.hypot(*(p2 - p1))) ** alpha, _EPS)
        t3 = t2 + max(float(np.hypot(*(p3 - p2))) ** alpha, _EPS)

        chord = float(np.hypot(*(p2 - p1)))
        m = int(max(6, math.ceil(chord / max(step, 1e-3))))
        t = np.linspace(t1, t2, m, endpoint=False)[:, None]

        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        seg = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2

        out_p.append(seg)
        frac = ((t - t1) / (t2 - t1)).ravel()
        out_w.append(w1 + (w2 - w1) * frac)

    return np.vstack(out_p), np.concatenate(out_w)


def _polyline_closed_lengths(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Per-segment vectors/lengths of a closed polyline and its total length."""
    d = np.roll(points, -1, axis=0) - points
    seg_len = np.hypot(d[:, 0], d[:, 1])
    return d, seg_len, float(seg_len.sum())


def _resample_closed(
    fine: np.ndarray, fine_w: np.ndarray, spacing: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a dense closed polyline at a uniform arclength ``spacing``."""
    _, seg_len, total = _polyline_closed_lengths(fine)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))  # len n+1, cum[-1] == total
    n_out = int(max(8, round(total / max(spacing, 1e-3))))
    targets = np.arange(n_out, dtype=np.float64) * (total / n_out)

    closed_p = np.vstack([fine, fine[:1]])
    closed_w = np.concatenate([fine_w, fine_w[:1]])
    x = np.interp(targets, cum, closed_p[:, 0])
    y = np.interp(targets, cum, closed_p[:, 1])
    w = np.interp(targets, cum, closed_w)
    return np.column_stack([x, y]), w


def _rng_int(rng: Any, n: int) -> int:
    """Draw an int in ``[0, n)`` from a Generator, RandomState or None."""
    if rng is None:
        rng = np.random.default_rng()
    if hasattr(rng, "integers"):
        return int(rng.integers(n))
    if hasattr(rng, "randint"):
        return int(rng.randint(n))
    return int(float(rng.random()) * n) % n


def _rng_uniform(rng: Any, low: float, high: float) -> float:
    if rng is None:
        rng = np.random.default_rng()
    if hasattr(rng, "uniform"):
        return float(rng.uniform(low, high))
    return float(low + (high - low) * rng.random())


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------


class Track:
    """A closed racing circuit built from coarse centreline waypoints."""

    def __init__(
        self,
        name: str,
        waypoints: Any,
        width: float,
        n_checkpoints: int = 24,
        resample_spacing: float = 2.0,
        description: str = "",
        widths: Optional[Sequence[float]] = None,
        start_index: int = 0,
        smooth: bool = True,
    ) -> None:
        self.name = str(name)
        self.description = str(description)
        self.resample_spacing = float(resample_spacing)
        self.smooth = bool(smooth)

        pts = _as_xy(waypoints)
        base_width = float(width)
        if base_width <= 0.0:
            raise ValueError("track width must be positive")
        if widths is None:
            w = np.full(len(pts), base_width, dtype=np.float64)
        else:
            w = np.asarray(widths, dtype=np.float64).ravel()
            if len(w) != len(pts):
                raise ValueError(
                    f"widths has {len(w)} entries but there are {len(pts)} waypoints"
                )
            if np.any(w <= 0.0):
                raise ValueError("per-waypoint widths must all be positive")

        # `start_index` indexes the *given* waypoints, so wrap it before the
        # de-duplication and remap it to the surviving point afterwards.
        start_index = int(start_index) % len(pts)
        pts, w, kept = _drop_duplicates(pts, w)
        start_index = int(np.argmin(np.abs(kept - start_index)))

        # Counter-clockwise ordering keeps the left-normal on the outside of the
        # loop and makes `outer`/`inner` mean the same thing on every track.
        if _signed_area(pts) < 0.0:
            pts = pts[::-1].copy()
            w = w[::-1].copy()
            start_index = len(pts) - 1 - start_index

        self.waypoints = pts
        self.waypoint_widths = w
        self.width = base_width
        self.uniform_width = bool(np.allclose(w, w[0]))
        self.start_index = int(start_index)
        self.n_checkpoints = int(max(1, n_checkpoints))

        # ---- dense curve -> uniform resample -------------------------------
        if smooth:
            fine, fine_w = _catmull_rom_closed(
                pts, w, step=max(0.2, self.resample_spacing / 8.0)
            )
        else:
            fine, fine_w = _densify_polygon(pts, w, max(0.2, self.resample_spacing / 8.0))

        # rotate the dense curve so that sample 0 is the requested start waypoint
        j = int(np.argmin(np.sum((fine - pts[self.start_index]) ** 2, axis=1)))
        fine = np.roll(fine, -j, axis=0)
        fine_w = np.roll(fine_w, -j)

        centerline, widths_r = _resample_closed(fine, fine_w, self.resample_spacing)
        self.centerline = np.ascontiguousarray(centerline)
        self.widths = np.ascontiguousarray(widths_r)
        n = len(self.centerline)
        if n < 8:
            raise ValueError("track resampled to fewer than 8 points; check the units")

        # ---- arclength, segments, frames -----------------------------------
        seg_d, seg_len, total = _polyline_closed_lengths(self.centerline)
        self._seg_d = np.ascontiguousarray(seg_d)
        self._seg_len = np.ascontiguousarray(seg_len)
        self._seg_len_safe = np.maximum(self._seg_len, _EPS)
        self._inv_len2 = 1.0 / np.maximum(self._seg_len ** 2, _EPS)
        self._seg_dir = self._seg_d / self._seg_len_safe[:, None]
        self.s = np.concatenate(([0.0], np.cumsum(self._seg_len)[:-1]))
        self.total_length = float(total)
        self._s_edges = np.concatenate((self.s, [self.total_length]))

        # central-difference tangents: on a circle this is the exact tangent
        fwd = np.roll(self.centerline, -1, axis=0) - self.centerline
        bwd = self.centerline - np.roll(self.centerline, 1, axis=0)
        tang = fwd / np.maximum(np.hypot(fwd[:, 0], fwd[:, 1]), _EPS)[:, None]
        tang += bwd / np.maximum(np.hypot(bwd[:, 0], bwd[:, 1]), _EPS)[:, None]
        tang /= np.maximum(np.hypot(tang[:, 0], tang[:, 1]), _EPS)[:, None]
        self.tangents = np.ascontiguousarray(tang)
        self.normals = np.ascontiguousarray(
            np.column_stack([-tang[:, 1], tang[:, 0]])
        )
        self.headings = np.arctan2(tang[:, 1], tang[:, 0])

        half = (self.widths * 0.5)[:, None]
        self.outer = np.ascontiguousarray(self.centerline + self.normals * half)
        self.inner = np.ascontiguousarray(self.centerline - self.normals * half)

        allpts = np.vstack([self.inner, self.outer])
        self.bounds = (
            float(allpts[:, 0].min()),
            float(allpts[:, 1].min()),
            float(allpts[:, 0].max()),
            float(allpts[:, 1].max()),
        )

        # signed curvature of the resampled centreline (1/m, + = turning left)
        self.curvature = self._compute_curvature()

        # ---- checkpoints ----------------------------------------------------
        # Checkpoint 0 is always centreline index 0, i.e. the start/finish line
        # at s = 0 (np.unique sorts, and arange starts at 0).  Load-bearing:
        # CarRacingEnv times every lap from one crossing of it to the next.
        k = int(min(self.n_checkpoints, n))
        cp_idx = np.unique((np.round(np.arange(k) * (n / k)).astype(int)) % n)
        self.checkpoint_indices = cp_idx
        self.n_checkpoints = int(len(cp_idx))
        self.checkpoints = np.ascontiguousarray(self.centerline[cp_idx])
        self.checkpoint_s = np.ascontiguousarray(self.s[cp_idx])
        self.checkpoint_gates = np.ascontiguousarray(
            np.stack([self.inner[cp_idx], self.outer[cp_idx]], axis=1)
        )  # (K, 2, 2): [0] = right/inner endpoint, [1] = left/outer endpoint

        # ---- lidar broad phase ----------------------------------------------
        # One flat array of edge segments (inner loop then outer loop), packed as
        # rows [ax, ay, dx, dy] so a candidate gather is a single fancy-index.
        ia_d, _, _ = _polyline_closed_lengths(self.inner)
        oa_d, _, _ = _polyline_closed_lengths(self.outer)
        edge_a = np.vstack([self.inner, self.outer])
        edge_d = np.vstack([ia_d, oa_d])
        self._edge_a = np.ascontiguousarray(edge_a)
        self._edge_d = np.ascontiguousarray(edge_d)
        self._edge_pack = np.ascontiguousarray(
            np.stack(
                [edge_a[:, 0], edge_a[:, 1], edge_d[:, 0], edge_d[:, 1]], axis=0
            )
        )  # (4, S)
        self._edge_lo = np.minimum(edge_a, edge_a + edge_d)
        self._edge_hi = np.maximum(edge_a, edge_a + edge_d)
        self._ray_grids: Dict[int, Any] = {}

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------

    def _compute_curvature(self) -> np.ndarray:
        """Signed curvature from the circumcircle of points spaced ~4 m apart.

        A 3-point stencil on adjacent 2 m samples is dominated by resampling
        noise, so the stencil is widened to a few metres before differencing.
        """
        n = len(self.centerline)
        step = int(max(1, round(3.0 / max(self.resample_spacing, 1e-3))))
        step = int(min(step, max(1, n // 4)))
        p0 = np.roll(self.centerline, step, axis=0)
        p1 = self.centerline
        p2 = np.roll(self.centerline, -step, axis=0)
        a = p1 - p0
        b = p2 - p1
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        la = np.hypot(a[:, 0], a[:, 1])
        lb = np.hypot(b[:, 0], b[:, 1])
        c = p2 - p0
        lc = np.hypot(c[:, 0], c[:, 1])
        denom = np.maximum(la * lb * lc, _EPS)
        return 2.0 * cross / denom

    @property
    def min_radius(self) -> float:
        """Tightest radius of curvature on the centreline, in metres."""
        k = np.abs(self.curvature)
        kmax = float(k.max())
        return float("inf") if kmax < _EPS else 1.0 / kmax

    # ------------------------------------------------------------------
    # loading / saving
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: Any, resample_spacing: float = 2.0) -> "Track":
        """Build a track from one of the JSON files in ``car_racing/tracks``."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not data.get("closed", True):
            raise ValueError(f"{p}: only closed circuits are supported")
        return cls(
            name=str(data.get("name", p.stem)),
            waypoints=data["waypoints"],
            width=float(data.get("width", 12.0)),
            n_checkpoints=int(data.get("n_checkpoints", 24)),
            resample_spacing=float(resample_spacing),
            description=str(data.get("description", "")),
            widths=data.get("widths"),
            start_index=int(data.get("start_index", 0)),
            smooth=bool(data.get("smooth", True)),
        )

    @classmethod
    def load(cls, name_or_path: Any, resample_spacing: float = 2.0) -> "Track":
        """Load by track name (``"oval"``) or by path to a JSON file."""
        if isinstance(name_or_path, Track):  # convenience: already a Track
            return name_or_path
        p = Path(str(name_or_path))
        if p.suffix.lower() == ".json" and p.exists():
            return cls.from_json(p, resample_spacing)
        candidate = TRACKS_DIR / f"{p.stem}.json"
        if candidate.exists():
            return cls.from_json(candidate, resample_spacing)
        if p.exists():
            return cls.from_json(p, resample_spacing)
        raise FileNotFoundError(
            f"no track {name_or_path!r}; available: {', '.join(cls.available()) or '(none)'}"
        )

    @staticmethod
    def available() -> List[str]:
        """Track names (file stems) found in ``car_racing/tracks``."""
        if not TRACKS_DIR.is_dir():
            return []
        return sorted(p.stem for p in TRACKS_DIR.glob("*.json"))

    def to_json(self, path: Any) -> None:
        """Write this track back out in the shipped JSON schema."""
        data: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "width": float(self.width),
            "closed": True,
            "start_index": int(self.start_index),
            "n_checkpoints": int(self.n_checkpoints),
            "waypoints": [[round(float(x), 4), round(float(y), 4)] for x, y in self.waypoints],
        }
        if not self.uniform_width:
            data["widths"] = [round(float(w), 4) for w in self.waypoint_widths]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")

    # ------------------------------------------------------------------
    # arclength lookups
    # ------------------------------------------------------------------

    def _wrap_s(self, s: ArrayLike) -> np.ndarray:
        return np.mod(np.asarray(s, dtype=np.float64), self.total_length)

    def _locate(self, s: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """Map arclength to ``(segment index, fraction along that segment)``."""
        sw = self._wrap_s(s)
        i = np.searchsorted(self._s_edges, sw, side="right") - 1
        i = np.clip(i, 0, len(self.centerline) - 1)
        t = (sw - self.s[i]) / self._seg_len_safe[i]
        return i, np.clip(t, 0.0, 1.0)

    def point_at(self, s: ArrayLike) -> np.ndarray:
        """Centreline point at arclength ``s`` (exact inverse of `project`'s s)."""
        i, t = self._locate(s)
        p = self.centerline[i] + self._seg_d[i] * np.asarray(t)[..., None]
        return p if p.ndim > 1 else p.ravel()

    def tangent_at(self, s: ArrayLike) -> np.ndarray:
        """Smoothed unit tangent at ``s`` (vertex tangents, linearly blended)."""
        i, t = self._locate(s)
        j = (i + 1) % len(self.centerline)
        tt = np.asarray(t)[..., None]
        v = self.tangents[i] * (1.0 - tt) + self.tangents[j] * tt
        v = v / np.maximum(np.hypot(v[..., 0], v[..., 1]), _EPS)[..., None]
        return v if v.ndim > 1 else v.ravel()

    def normal_at(self, s: ArrayLike) -> np.ndarray:
        """Smoothed unit left-normal at ``s``."""
        v = self.tangent_at(s)
        return np.stack([-v[..., 1], v[..., 0]], axis=-1)

    def frame_at(self, s: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(point, tangent, left-normal)`` of the *segment* containing ``s``.

        Unlike :meth:`tangent_at` this uses the chord direction of the segment,
        which makes it the exact inverse of :meth:`project`:
        ``point + lateral_offset * normal`` reproduces the queried point.
        """
        i, t = self._locate(s)
        tt = np.asarray(t)[..., None]
        p = self.centerline[i] + self._seg_d[i] * tt
        d = self._seg_dir[i]
        nrm = np.stack([-d[..., 1], d[..., 0]], axis=-1)
        if p.ndim == 1:
            return p, d, nrm
        return p, d, nrm

    def heading_at(self, s: ArrayLike) -> float:
        """Centreline tangent heading in radians at arclength ``s``."""
        v = self.tangent_at(s)
        h = np.arctan2(v[..., 1], v[..., 0])
        return float(h) if np.ndim(h) == 0 else h

    def width_at(self, s: ArrayLike) -> float:
        """Full track width in metres at arclength ``s``."""
        if self.uniform_width:
            w = np.broadcast_to(np.float64(self.widths[0]), np.shape(s))
            return float(self.widths[0]) if np.ndim(s) == 0 else np.array(w)
        i, t = self._locate(s)
        j = (i + 1) % len(self.centerline)
        w = self.widths[i] * (1.0 - t) + self.widths[j] * t
        return float(w) if np.ndim(w) == 0 else w

    def curvature_at(self, s: ArrayLike) -> float:
        """Signed curvature (1/m, positive = left-hand corner) at ``s``."""
        i, t = self._locate(s)
        j = (i + 1) % len(self.centerline)
        k = self.curvature[i] * (1.0 - t) + self.curvature[j] * t
        return float(k) if np.ndim(k) == 0 else k

    # ------------------------------------------------------------------
    # projection
    # ------------------------------------------------------------------

    def project(self, x: float, y: float) -> Tuple[float, float, int]:
        """Project ``(x, y)`` onto the centreline.

        Returns ``(s, lateral_offset, index)`` where ``s`` is the arclength of
        the closest centreline point, ``lateral_offset`` is signed with positive
        meaning left of the direction of travel (towards ``outer``), and
        ``index`` is the nearest centreline vertex index.
        """
        px = self.centerline[:, 0]
        py = self.centerline[:, 1]
        dx = self._seg_d[:, 0]
        dy = self._seg_d[:, 1]
        wx = x - px
        wy = y - py
        t = np.clip((wx * dx + wy * dy) * self._inv_len2, 0.0, 1.0)
        rx = wx - t * dx
        ry = wy - t * dy
        d2 = rx * rx + ry * ry
        i = int(np.argmin(d2))
        ti = float(t[i])
        length = float(self._seg_len_safe[i])
        s = float(self.s[i]) + ti * length
        if s >= self.total_length:
            s -= self.total_length
        # signed distance = cross(segment direction, offset vector)
        lateral = float((dx[i] * ry[i] - dy[i] * rx[i]) / length)
        index = i if ti < 0.5 else (i + 1) % len(self.centerline)
        return s, lateral, int(index)

    def project_many(self, xs: ArrayLike, ys: ArrayLike):
        """Vectorised :meth:`project` for ``M`` points -> ``(s, lateral, index)``."""
        qx = np.asarray(xs, dtype=np.float64).ravel()[:, None]
        qy = np.asarray(ys, dtype=np.float64).ravel()[:, None]
        dx = self._seg_d[None, :, 0]
        dy = self._seg_d[None, :, 1]
        wx = qx - self.centerline[None, :, 0]
        wy = qy - self.centerline[None, :, 1]
        t = np.clip((wx * dx + wy * dy) * self._inv_len2[None, :], 0.0, 1.0)
        rx = wx - t * dx
        ry = wy - t * dy
        d2 = rx * rx + ry * ry
        i = np.argmin(d2, axis=1)
        rows = np.arange(len(i))
        ti = t[rows, i]
        length = self._seg_len_safe[i]
        s = np.mod(self.s[i] + ti * length, self.total_length)
        lateral = (
            self._seg_d[i, 0] * ry[rows, i] - self._seg_d[i, 1] * rx[rows, i]
        ) / length
        index = np.where(ti < 0.5, i, (i + 1) % len(self.centerline))
        return s, lateral, index

    def is_on_track(self, x: float, y: float) -> bool:
        """True when the point lies between the two edges."""
        s, lateral, _ = self.project(x, y)
        return bool(abs(lateral) <= self.width_at(s) * 0.5)

    # ------------------------------------------------------------------
    # lidar
    # ------------------------------------------------------------------

    def _ray_grid(self, max_range: float):
        """Broad-phase grid metadata for ``max_range`` (cells filled on demand).

        A cell holds the ``(4, K)`` pack of every edge segment that could be hit
        by a ray starting anywhere inside it, already gathered, so a raycast
        costs one list index instead of a fancy-index gather.

        The packs are built **lazily**, on the first ray fired from that cell:
        eagerly gathering every cell would copy most of the segment array into
        every cell of a compact circuit (tens of MB per :class:`Track`, times
        eight subprocesses), while a car only ever visits the handful of cells
        the ribbon passes through.
        """
        key = int(round(max_range * 100.0))
        grid = self._ray_grids.get(key)
        if grid is not None:
            return grid

        lo = self._edge_lo.min(axis=0) - max_range
        hi = self._edge_hi.max(axis=0) + max_range
        # Cell size is a memory/speed trade: smaller cells cull more segments per
        # ray but touch more cells. ~0.15 * max_range measured fastest here.
        cell = float(max(8.0, min(40.0, max_range * 0.15)))
        nx = int(max(1, math.ceil((hi[0] - lo[0]) / cell)))
        ny = int(max(1, math.ceil((hi[1] - lo[1]) / cell)))
        cells: List[Optional[np.ndarray]] = [None] * (nx * ny)
        grid = (float(lo[0]), float(lo[1]), cell, nx, ny, cells)
        self._ray_grids[key] = grid
        return grid

    def _ray_cell(self, grid, ci: int, max_range: float) -> np.ndarray:
        """Candidate segment pack for grid cell ``ci``, building it if needed."""
        x0, y0, cell, nx, _ny, cells = grid
        pack = cells[ci]
        if pack is not None:
            return pack
        cx, cy = ci % nx, ci // nx
        bx0 = x0 + cx * cell
        by0 = y0 + cy * cell
        # A ray starts inside the cell and reaches at most `max_range`, so only
        # segments whose bounding box, grown by max_range, meets the cell matter.
        e_lo = self._edge_lo
        e_hi = self._edge_hi
        hit = (
            (e_lo[:, 0] - max_range <= bx0 + cell)
            & (e_hi[:, 0] + max_range >= bx0)
            & (e_lo[:, 1] - max_range <= by0 + cell)
            & (e_hi[:, 1] + max_range >= by0)
        )
        pack = np.ascontiguousarray(self._edge_pack[:, np.flatnonzero(hit)])
        cells[ci] = pack
        return pack

    def raycast(
        self,
        x: float,
        y: float,
        heading: float,
        angles: ArrayLike,
        max_range: float = 100.0,
    ) -> np.ndarray:
        """Distances to the nearest track edge along a fan of rays.

        ``angles`` are offsets in radians relative to ``heading``.  The result is
        ``(M,)`` metres, clipped to ``max_range`` for rays that hit nothing.
        Fully vectorised: every candidate edge segment is tested at once.
        """
        ang = np.asarray(angles, dtype=np.float64).ravel()
        if ang.size == 0:
            return np.zeros(0, dtype=np.float64)
        max_range = float(max_range)

        grid = self._ray_grid(max_range)
        x0, y0, cell, nx, ny, _cells = grid
        cx = int(math.floor((x - x0) / cell))
        cy = int(math.floor((y - y0) / cell))
        if 0 <= cx < nx and 0 <= cy < ny:
            pack = self._ray_cell(grid, cy * nx + cx, max_range)
        else:  # far outside the padded grid: nothing is within range anyway
            pack = self._edge_pack
        if pack.shape[1] == 0:
            return np.full(ang.shape, max_range, dtype=np.float64)

        ax = pack[0] - x
        ay = pack[1] - y
        dx = pack[2]
        dy = pack[3]

        a = ang + float(heading)
        cs = np.cos(a)[:, None]
        sn = np.sin(a)[:, None]

        # ray:  P = O + t * R (t >= 0)        segment: P = A + u * D (0 <= u <= 1)
        # t = cross(A-O, D) / cross(R, D),    u = cross(A-O, R) / cross(R, D)
        denom = cs * dy[None, :] - sn * dx[None, :]
        # NaN on near-parallel rays: every later comparison is then False, which
        # rejects the segment without a special case (and without a 0/0 hit).
        denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
        tnum = ax * dy - ay * dx  # independent of the ray direction
        unum = ax[None, :] * sn - ay[None, :] * cs
        with np.errstate(invalid="ignore", divide="ignore"):
            t = tnum[None, :] / denom
            u = unum / denom
            ok = (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
        t = np.where(ok, t, max_range)
        out = t.min(axis=1)
        return np.minimum(out, max_range)

    # ------------------------------------------------------------------
    # poses, progress, checkpoints
    # ------------------------------------------------------------------

    def start_pose(self, index: Optional[int] = None) -> Tuple[float, float, float]:
        """``(x, y, heading)`` on the centreline at ``index`` (default: the line)."""
        i = 0 if index is None else int(index) % len(self.centerline)
        p = self.centerline[i]
        return float(p[0]), float(p[1]), float(self.headings[i])

    def sample_pose(
        self, rng: Any, jitter_lateral: float = 0.0
    ) -> Tuple[float, float, float, int]:
        """Random on-track spawn: ``(x, y, heading, index)``.

        ``jitter_lateral`` is the half-width in metres of the uniform lateral
        offset; it is clamped so the spawn always starts on the track.
        """
        i = _rng_int(rng, len(self.centerline))
        lat = 0.0
        if jitter_lateral:
            limit = min(abs(float(jitter_lateral)), 0.9 * 0.5 * float(self.widths[i]))
            lat = _rng_uniform(rng, -limit, limit)
        p = self.centerline[i] + self.normals[i] * lat
        return float(p[0]), float(p[1]), float(self.headings[i]), int(i)

    def progress_delta(self, s_prev: float, s_now: float) -> float:
        """Signed arclength travelled, wrapping at the start/finish line.

        Shortest-path convention: the result is in ``(-L/2, +L/2]``, so crossing
        the line forwards is a small positive number and dropping back over it is
        a small negative one.
        """
        L = self.total_length
        d = math.fmod(float(s_now) - float(s_prev), L)
        if d <= -0.5 * L:
            d += L
        elif d > 0.5 * L:
            d -= L
        return float(d)

    def checkpoint_index_for_s(self, s: float) -> int:
        """Index of the last checkpoint at or before ``s``.

        That is the checkpoint sector the position currently sits in; the
        checkpoint still ahead is ``(result + 1) % n_checkpoints``.
        """
        sw = float(np.mod(float(s), self.total_length))
        i = int(np.searchsorted(self.checkpoint_s, sw, side="right")) - 1
        return int(i % self.n_checkpoints)

    # ------------------------------------------------------------------

    def summary(self) -> str:
        """One-line description used by scripts and banners."""
        return (
            f"{self.name}: {self.total_length:.1f} m, {len(self.centerline)} points, "
            f"width {self.width:.1f} m, {self.n_checkpoints} checkpoints, "
            f"min radius {self.min_radius:.1f} m"
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"<Track {self.name!r} length={self.total_length:.1f}m "
            f"n={len(self.centerline)} width={self.width:.1f}m>"
        )


def _densify_polygon(
    points: np.ndarray, widths: np.ndarray, step: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear densification of the raw waypoint polygon (``smooth=False``)."""
    out_p: List[np.ndarray] = []
    out_w: List[np.ndarray] = []
    n = len(points)
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]
        m = int(max(2, math.ceil(float(np.hypot(*(p2 - p1))) / max(step, 1e-3))))
        f = np.linspace(0.0, 1.0, m, endpoint=False)[:, None]
        out_p.append(p1 + (p2 - p1) * f)
        out_w.append(widths[i] + (widths[(i + 1) % n] - widths[i]) * f.ravel())
    return np.vstack(out_p), np.concatenate(out_w)
