"""Drive the car yourself with the keyboard -- the dynamics sanity check.

This is the tool to reach for *before* any RL exists: it drives :class:`Car`
and :class:`Track` directly, with no gymnasium env in the loop, so a broken
observation space or reward cannot stop you from feeling whether 400 bhp and
mu = 1.1 behave like a car.  Lap timing is done here with the same rules the
env uses (ordered checkpoints, laps from start/finish line to start/finish
line, an untimed out-lap when not starting on the line), so the times are
comparable.  It is free practice: laps are counted, never capped.

    python -m car_racing.viz.manual_drive --bhp 600 --track chicane

Controls
    Up / W         throttle            R      reset to the start line
    Down / S       brake               Tab    next track
    Left/Right, A/D steer              L      lidar on/off
    Space          full brake          C      chase camera on/off
    P              pause               Esc/Q  quit

``config.yaml`` is watched while the sim runs: save the file and the new
``car.*`` and ``sim.*`` values (dt, substeps, integrator, grip_allocation) are
applied to the live car (a line is printed saying what changed),
which makes "is 300 bhp enough?" a five-second experiment.
"""

from __future__ import annotations

import argparse
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pygame

from ..config import (
    DEFAULT_CONFIG_PATH,
    ConfigWatcher,
    build_arg_parser,
    config_from_args,
    describe_overrides,
    load_yaml,
    parse_overrides,
)
from ..env.track import Track
from ..physics.car import Car, CarParams
from .render import Renderer

__all__ = ["LapTimer", "ManualDriver", "keys_to_controls", "main"]


# --------------------------------------------------------------------------
# keyboard
# --------------------------------------------------------------------------
def _held(keys: Any, *codes: int) -> bool:
    """True if any of ``codes`` is down.

    Accepts pygame's ``ScancodeWrapper``, a plain dict (used by the automated
    tests, which inject synthetic key states) or an empty sequence.
    """
    if not keys:
        return False
    for code in codes:
        try:
            if keys[code]:
                return True
        except (IndexError, KeyError, TypeError):
            continue
    return False


def keys_to_controls(
    keys: Any,
    prev: Tuple[float, float, float],
    dt: float,
) -> Tuple[float, float, float]:
    """Ramp the digital keys into analogue ``(steer, throttle, brake)``.

    A keyboard has no travel, so throttle/brake/steer are slewed toward the
    commanded value instead of snapping.  Without this the car is undriveable:
    full lock in one tick just saturates the friction circle.
    """
    steer, throttle, brake = prev

    want_throttle = 1.0 if _held(keys, pygame.K_UP, pygame.K_w) else 0.0
    want_brake = 1.0 if _held(keys, pygame.K_DOWN, pygame.K_s) else 0.0
    if _held(keys, pygame.K_SPACE):  # handbrake: instant, full, cuts throttle
        want_brake = 1.0
        want_throttle = 0.0

    left = _held(keys, pygame.K_LEFT, pygame.K_a)
    right = _held(keys, pygame.K_RIGHT, pygame.K_d)
    want_steer = (1.0 if left else 0.0) - (1.0 if right else 0.0)

    def slew(value: float, target: float, up: float, down: float) -> float:
        rate = up if abs(target) > abs(value) else down
        delta = target - value
        limit = rate * dt
        if delta > limit:
            delta = limit
        elif delta < -limit:
            delta = -limit
        return value + delta

    throttle = slew(throttle, want_throttle, 3.0, 6.0)
    brake = slew(brake, want_brake, 8.0, 8.0)
    # Self-centring steering: quicker to return than to apply, like a real rack.
    steer = slew(steer, want_steer, 2.6, 4.5)
    if want_steer == 0.0 and abs(steer) < 0.02:
        steer = 0.0
    return (
        float(np.clip(steer, -1.0, 1.0)),
        float(np.clip(throttle, 0.0, 1.0)),
        float(np.clip(brake, 0.0, 1.0)),
    )


# --------------------------------------------------------------------------
# lap timing
# --------------------------------------------------------------------------
class LapTimer:
    """Ordered-checkpoint lap validation and timing, with the env's rules.

    A local copy of :class:`car_racing.env.car_env.CarRacingEnv`'s rule so that
    manual driving works even when the env is broken, and so the times are
    comparable with the env's:

    * laps run start/finish line to start/finish line (checkpoint 0 sits on the
      line, ``s = 0``); a lap only counts when every other checkpoint was
      passed *in order* since the last crossing, so cutting the circuit or
      reversing over the line does not score;
    * a car that starts more than :attr:`ON_LINE_TOL` metres from the line is on
      an untimed *out-lap* (``out_lap``) until it first crosses it forwards,
      which starts the clock; ``lap_time`` is the time since the start until
      then;
    * the crossing instant is interpolated inside the physics step.
    """

    #: Metres from the line within which a start counts as "on the line".
    ON_LINE_TOL = 1.0

    def __init__(self, track: Track) -> None:
        self.track = track
        self.reset(0.0, 0.0)

    def reset(self, s: float, sim_time: float = 0.0) -> None:
        """Restart timing with the car sitting at arclength ``s``."""
        self.s = float(s)
        self.lap = 0
        self.checkpoints_hit = 0
        self.lap_times: List[float] = []
        self.last_lap_time: Optional[float] = None
        self.best_lap_time: Optional[float] = None
        self.total_progress_m = 0.0
        self._lap_start = float(sim_time)
        self._time = float(sim_time)
        track = self.track
        k = track.n_checkpoints
        line_gap = track.progress_delta(float(track.checkpoint_s[0]), self.s)
        if abs(line_gap) < self.ON_LINE_TOL:
            # On the line: timed from now, and the line counts as just crossed
            # even from a hair behind it, so checkpoint 1 is the one due.
            self.out_lap = False
            self.next_checkpoint = 1 % k
        else:
            self.out_lap = True
            sector = track.checkpoint_index_for_s(self.s)
            self.next_checkpoint = (sector + 1) % k

    @property
    def lap_time(self) -> float:
        """Seconds on the current lap (since the start, on the out-lap)."""
        return self._time - self._lap_start

    def update(self, s: float, sim_time: float, v_max_step: float,
               on_track: bool = False) -> int:
        """Advance to arclength ``s``; returns the number of laps just completed.

        ``v_max_step`` caps the credited arclength: a car that has left the
        circuit projects onto a different part of it, and an uncapped jump would
        hand out free checkpoints (the env clamps the same way).  ``on_track``
        (the car on the tarmac at both ends of the step) lets the checkpoints
        use the uncapped projection, as the env does: on the inside of a corner
        the projection hops across polyline vertices faster than the cap at low
        speed, and checkpoints sit exactly on vertices, so a capped step could
        leave the due checkpoint just behind the car for a whole lap.
        """
        step_dt = max(float(sim_time) - self._time, 0.0)
        self._time = float(sim_time)
        ds_true = self.track.progress_delta(self.s, s)
        cap = abs(v_max_step) + 0.25
        ds = min(max(ds_true, -cap), cap)
        s_prev = self.s
        self.s = float(s)
        self.total_progress_m += ds

        laps = self._advance(s_prev, ds_true if on_track else ds, step_dt)
        for lap_time in laps:
            self.lap += 1
            self.lap_times.append(lap_time)
            self.last_lap_time = lap_time
            if self.best_lap_time is None or lap_time < self.best_lap_time:
                self.best_lap_time = lap_time
        return len(laps)

    def _advance(self, s_prev: float, ds: float, step_dt: float = 0.0) -> List[float]:
        """Consume every checkpoint crossed forwards in ``[s_prev, s_prev+ds]``.

        Returns the times of the timed laps completed (the out-lap's line
        crossing only starts the clock).
        """
        if ds <= 0.0:
            return []
        track = self.track
        total = track.total_length
        cp_s = track.checkpoint_s
        k = track.n_checkpoints
        laps: List[float] = []
        remaining = ds
        cursor = s_prev
        for _ in range(k + 1):
            cp = self.next_checkpoint
            gap = math.fmod(float(cp_s[cp]) - cursor, total)
            if gap <= 0.0:
                gap += total
            if gap > remaining + 1e-9:
                break
            remaining -= gap
            cursor = float(cp_s[cp])
            self.next_checkpoint = (cp + 1) % k
            if cp != 0:
                self.checkpoints_hit += 1
                continue
            # The start/finish line.  Checkpoints are consumed in order and a
            # timed lap starts with checkpoint 1 due, so reaching 0 off anything
            # but the out-lap means every sector was driven.  `remaining` of
            # the step's `ds` metres lie past the line: interpolate the instant.
            t_cross = self._time - step_dt * (max(remaining, 0.0) / ds)
            if self.out_lap:
                self.out_lap = False
            else:
                laps.append(max(t_cross - self._lap_start, 1e-6))
            self._lap_start = t_cross
            self.checkpoints_hit = 0
        return laps


# --------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------
class ManualDriver:
    """Car + track + lap timer, stepped by keyboard input.

    Deliberately free of any pygame *window*: :meth:`step` takes a key-state
    mapping, so the whole loop can be exercised headlessly by feeding it
    synthetic key states.
    """

    def __init__(self, cfg: Dict[str, Any], track: Optional[Any] = None) -> None:
        self.cfg = cfg
        tcfg = cfg.get("track", {}) or {}
        spacing = float(tcfg.get("resample_spacing", 2.0) or 2.0)
        if isinstance(track, Track):
            self.track = track
        else:
            self.track = Track.load(track or tcfg.get("name", "oval"), resample_spacing=spacing)

        self.params = CarParams.from_config(cfg)
        self.car = Car.from_config(cfg)
        self.dt = float(self.car.dt)
        self.timer = LapTimer(self.track)
        self.controls: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.sim_time = 0.0
        self.off_track = False
        self.lateral = 0.0
        self.index = 0
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, index: Optional[int] = None) -> None:
        """Put the car back on the start line (or at centreline ``index``).

        From the line the first lap is timed at once (a standing start); from
        anywhere else the car is on an untimed out-lap until it reaches the line.
        """
        x, y, heading = self.track.start_pose(index)
        self.car.reset(x=x, y=y, heading=heading, speed=0.0)
        self.sim_time = 0.0
        self.controls = (0.0, 0.0, 0.0)
        s, lateral, idx = self.track.project(x, y)
        self.lateral = lateral
        self.index = idx
        self.off_track = False
        self.timer.reset(s, 0.0)

    def set_track(self, track: Any) -> None:
        """Switch circuits (Tab) and restart the lap timer."""
        if not isinstance(track, Track):
            spacing = float((self.cfg.get("track", {}) or {}).get("resample_spacing", 2.0) or 2.0)
            track = Track.load(track, resample_spacing=spacing)
        self.track = track
        self.timer = LapTimer(track)
        self.reset()

    def apply_config(self, cfg: Dict[str, Any]) -> List[str]:
        """Hot-reload the physics from a freshly read config.

        Returns one line per ``car``/``sim`` leaf that actually changed (and per
        ``sim`` value that was rejected), which is what the console line prints.
        """
        car = self.car
        old = self.params.to_dict()
        sim_keys = ("dt", "substeps", "integrator", "grip_allocation")
        old_sim = {key: getattr(car, key) for key in sim_keys}
        self.cfg = cfg
        self.params = CarParams.from_config(cfg)
        car.set_params(self.params)

        # sim.* are plain Car attributes, which Car only validates in its
        # constructor -- so each is checked here, and one bad value neither
        # blocks the others nor reaches the integrator.
        sim = cfg.get("sim", {}) or {}
        rejected: List[str] = []
        try:
            car.dt = max(float(sim.get("dt", car.dt)), 1e-6)
        except (TypeError, ValueError):
            rejected.append(f"sim.dt: {sim.get('dt')!r} rejected (not a number)")
        try:
            car.substeps = max(1, int(sim.get("substeps", car.substeps)))
        except (TypeError, ValueError):
            rejected.append(f"sim.substeps: {sim.get('substeps')!r} rejected (not an integer)")
        for key, allowed in (("integrator", ("rk4", "euler")),
                             ("grip_allocation", ("lateral_priority", "proportional"))):
            value = str(sim.get(key, getattr(car, key))).lower().strip()
            if value in allowed:
                setattr(car, key, value)
            else:
                rejected.append(f"sim.{key}: {sim.get(key)!r} rejected "
                                f"({' | '.join(allowed)}), kept {getattr(car, key)}")
        self.dt = float(car.dt)

        new = self.params.to_dict()
        changes = [
            f"{k}: {old[k]:g} -> {new[k]:g}"
            for k in new
            if abs(new[k] - old.get(k, new[k])) > 1e-12
        ]
        for key in sim_keys:
            before, after = old_sim[key], getattr(car, key)
            if before != after:
                shown = (f"{before:g} -> {after:g}" if isinstance(after, float)
                         else f"{before} -> {after}")
                changes.append(f"sim.{key}: {shown}")
        return changes + rejected

    # ------------------------------------------------------------------
    def step(self, keys: Any, dt: Optional[float] = None) -> Dict[str, Any]:
        """One physics tick from a key-state mapping; returns an ``info`` dict."""
        dt = self.dt if dt is None else float(dt)
        self.controls = keys_to_controls(keys, self.controls, dt)
        steer, throttle, brake = self.controls
        v_prev = self.car.state.speed
        self.car.step(throttle=throttle, brake=brake, steer=steer, dt=dt)
        self.sim_time += dt

        st = self.car.state
        s, lateral, index = self.track.project(st.x, st.y)
        self.lateral = lateral
        self.index = index
        was_off = self.off_track
        self.off_track = abs(lateral) > 0.5 * float(self.track.width_at(s))
        self.timer.update(s, self.sim_time, 2.5 * max(v_prev, st.speed) * dt,
                          on_track=not (was_off or self.off_track))
        return self.info()

    def info(self) -> Dict[str, Any]:
        """The same info dict the gym env produces, so the panel is identical."""
        timer = self.timer
        steer, throttle, brake = self.controls
        return {
            "lap": timer.lap,
            "lap_time": timer.lap_time,
            "last_lap_time": timer.last_lap_time,
            "best_lap_time": timer.best_lap_time,
            "lap_times": list(timer.lap_times),
            # Line-to-line laps, so on a timed lap this is the lap fraction.
            "progress": float((timer.s / self.track.total_length) % 1.0),
            "out_lap": bool(timer.out_lap),
            "total_progress_m": timer.total_progress_m,
            "speed": float(self.car.state.speed),
            "lateral_offset": float(self.lateral),
            "off_track": bool(self.off_track),
            "next_checkpoint": int(timer.next_checkpoint),
            "checkpoints_hit": int(timer.checkpoints_hit),
            "telemetry": self.car.telemetry,
            "params": self.params.to_dict(),
            "track_name": self.track.name,
            "action": np.array([steer, throttle, brake], dtype=np.float32),
        }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """The same override dict ``config_from_args`` applies, for ConfigWatcher.

    The watcher has to re-apply the command line on every reload, otherwise
    saving config.yaml would silently undo ``--bhp 600``.
    """
    overrides: Dict[str, Any] = {}
    overrides.update(parse_overrides(getattr(args, "set_overrides", []) or []))
    for name, value in vars(args).items():
        if name.startswith("cfg__") and value is not None:
            overrides[name[len("cfg__"):]] = value
    return overrides


def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the flags specific to manual driving."""
    parser = build_arg_parser(description="Drive the car with the keyboard.")
    # --track is an exact match, so it wins over the auto-generated
    # --track.name / --track.resample_spacing prefixes.
    parser.add_argument("--track", default=None, metavar="NAME",
                        help="track stem or path (default: config track.name)")
    parser.add_argument("--frames", type=int, default=0, metavar="N",
                        help="quit after N frames (0 = run until Esc); for smoke tests")
    parser.add_argument("--no-display", action="store_true",
                        help="run the loop without opening a window")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``python -m car_racing.viz.manual_drive``."""
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    overrides = _overrides_from_args(args)

    tracks = Track.available() or ["oval"]
    name = args.track or (cfg.get("track", {}) or {}).get("name", "oval")
    driver = ManualDriver(cfg, track=name)
    try:
        track_idx = tracks.index(driver.track.name)
    except ValueError:
        track_idx = 0

    base = load_yaml(getattr(args, "config", None) or DEFAULT_CONFIG_PATH)
    changed = describe_overrides(cfg, base)
    print(f"[manual] {driver.track.summary()}")
    print(f"[manual] {driver.params.bhp:.0f} bhp, {driver.params.mass:.0f} kg, "
          f"mu {driver.params.friction_coefficient:.2f}, "
          f"Cd {driver.params.drag_coefficient:.2f}, Cl {driver.params.lift_coefficient:+.2f}")
    if changed:
        print(f"[manual] overrides: {', '.join(changed)}")
    print("[manual] arrows/WASD drive, Space handbrake, R reset, Tab track, "
          "L lidar, C camera, P pause, Esc quit")

    renderer = Renderer(
        driver.track, cfg,
        caption=f"car_racing - manual - {driver.track.name}",
        display=not args.no_display,
    )
    watcher = ConfigWatcher(getattr(args, "config", None) or DEFAULT_CONFIG_PATH,
                            overrides=overrides)

    fps = int((cfg.get("render", {}) or {}).get("fps", 60) or 60)
    # Free practice: env.laps_to_finish is an episode length for the agent and
    # means nothing here, so the panel shows "LAP n" and never sticks at "3/3".
    renderer.laps_to_finish = 0
    # One draw per display frame here, not one per env step.
    renderer.sample_hz = float(fps)
    paused = False
    accumulator = 0.0
    frames = 0
    reset_trail = True
    help_line = "W/UP throttle   S/DOWN brake   A,D steer   SPACE handbrake"

    try:
        while True:
            events = renderer.poll_events()
            if events.get("quit"):
                break
            if events.get("reset"):
                driver.reset()
                reset_trail = True
            if events.get("pause"):
                paused = not paused
            if events.get("next_track") and len(tracks) > 1:
                track_idx = (track_idx + 1) % len(tracks)
                driver.set_track(tracks[track_idx])
                renderer.set_track(driver.track)
                if pygame.display.get_init():
                    pygame.display.set_caption(f"car_racing - manual - {driver.track.name}")
                reset_trail = True
                print(f"[manual] {driver.track.summary()}")

            if watcher.poll():
                diffs = driver.apply_config(watcher.config)
                print(f"[config] reloaded {watcher.path.name}: "
                      + (", ".join(diffs) if diffs else "no physics change"))

            frame_dt = renderer.tick(fps)
            # Fixed-step physics driven by real elapsed time, capped so a stall
            # (window drag, a breakpoint) cannot spiral into a hundred steps.
            if not paused:
                accumulator = min(accumulator + frame_dt, 8.0 * driver.dt)
                while accumulator >= driver.dt:
                    driver.step(events.get("keys"), driver.dt)
                    accumulator -= driver.dt
            info = driver.info()

            renderer.draw(
                driver.car.state, driver.car.telemetry, info,
                extras={
                    "subtitle": "MANUAL DRIVE",
                    "paused": paused,
                    "help": help_line,
                    "keys_help": "ESC quit  R reset  TAB track  L lidar  C cam  P pause",
                    "reset_trail": reset_trail,
                },
            )
            reset_trail = False
            frames += 1
            if args.frames and frames >= args.frames:
                break
    finally:
        renderer.close()

    best = driver.timer.best_lap_time
    summary = f"[manual] {frames} frames, {driver.timer.lap} laps"
    print(f"{summary}, best {best:.3f} s" if best else f"{summary}, no complete lap")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
