"""The Gymnasium environment: a car, a circuit, a lidar fan and a lap timer.

``CarRacingEnv`` glues :class:`car_racing.physics.Car` (the friction-circle
bicycle model) to :class:`car_racing.env.track.Track` (the circuit geometry) and
exposes the result as a standard ``gymnasium.Env`` so stable-baselines3 can
train on it.

Observation (float32, ``7 + n_lidar`` entries, in this exact order)::

    0   speed / 60
    1   yaw_rate * wheelbase / max(speed, 1)      lateral-velocity proxy, +-1
    2   yaw_rate / 3
    3   heading error to the next checkpoint / pi
    4   heading error to the centreline tangent / pi
    5   lateral offset / (width / 2)              + = driver's left
    6   progress fraction s / total_length        [0, 1)
    7.. n_lidar ray distances / lidar_max_range

Action is ``[steer, throttle, brake]`` with steer in ``[-1, 1]`` (positive =
left, matching the CCW-positive heading convention) and the pedals in ``[0, 1]``.

Lap validity is an **ordered checkpoint counter**: the track's checkpoints are
numbered along the centreline, the env remembers which one is due next, and only
a forward pass over *that* checkpoint advances the counter.  Driving backwards
over a checkpoint does not un-count it, and cutting a sector out means the
counter simply never advances, so the lap never completes.

Laps are timed **start/finish line to start/finish line**.  Checkpoint 0 sits on
the line (``s = 0``), and a lap is credited when the car crosses it having
passed every other checkpoint in order since the previous crossing.  A car
spawned away from the line (``env.random_start``) starts on an untimed
**out-lap**: its first line crossing counts no lap and pays no bonus, it just
starts the lap timer.  A car spawned on the line (within a metre) is timed from
``t = 0``; that standing/rolling-start lap covers the full distance, so it can
never beat a flying lap.  ``lap``, ``lap_times``, ``best_lap_time``,
``laps_to_finish`` and the lap bonus all count timed laps only, and
``info["out_lap"]`` says which kind of lap is running (``info["lap_time"]`` is
the time since spawn during the out-lap).  During a timed lap ``info["progress"]``
is therefore the lap fraction.  The crossing instant is interpolated inside the
physics substep, so lap times are not quantised to ``sim.dt``.

Progress is measured by projecting the car onto the centreline, which is only
single-valued *on* the track: a car far outside the boundary can project onto a
different part of the circuit entirely (the opposite straight of the oval, the
far leg of a hairpin) and appear to gain a hundred metres in one tick.  Each
step's progress *reward* is therefore capped at what the car could physically
have covered; ``env.projection_jumps`` counts how often that cap had to bite.
Checkpoint bookkeeping uses the uncapped projection whenever the car is on the
track, so a cap that bites for a harmless reason (see :meth:`CarRacingEnv.step`)
can never skip a checkpoint.

Rendering is delegated to :class:`car_racing.viz.render.Renderer`, imported
lazily inside :meth:`CarRacingEnv.render` so the environment is fully usable
(and trainable) on a machine with no display and no renderer module at all.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from ..config import load_config
from ..physics.car import Car, CarParams
from .track import Track

__all__ = ["CarRacingEnv", "make_env", "ENV_ID"]

ENV_ID = "CarRacing-Circuit-v0"

# Observation normalisation constants (contract-fixed).
_SPEED_NORM = 60.0
_YAW_NORM = 3.0

# Headroom on the observation Box.  The vector is clipped to these bounds, so
# they only need to be wide enough not to throw away information that the policy
# could use: lateral offset is reported in half-widths and the car is normally
# terminated at |1|, speed cannot exceed car.max_speed / 60.
_LATERAL_CLIP = 4.0
_YAW_CLIP = 2.0

# "Stuck" detector defaults (the contract's parking guard).  Overridable from
# cfg["env"] with the same names, or by constructor keyword.
# Parking guard: the car must gain at least _STUCK_MIN_PROGRESS metres of
# centreline progress in every _STUCK_TIME window.  A plain "speed below X"
# timer is gameable - an untrained policy whose throttle and brake cancel
# creeps at ~X m/s, the timer keeps resetting, and every early episode burns
# the full step budget going nowhere.  A progress window also catches
# driving backwards and circling in place, which a speed test never sees.
_STUCK_MIN_PROGRESS = 5.0  # m
_STUCK_TIME = 3.0  # s

# A spawn within this many metres of the start/finish line (along the
# centreline) counts as "on the line": its first lap is timed from t = 0
# instead of starting with an out-lap.  Wide enough to absorb projection
# round-off either side of s = 0, far below any lap-time resolution.
_ON_LINE_TOL = 1.0  # m

# Loaded tracks are shared per process: a Track costs a few hundred kB of
# geometry plus lazily-built raycast grids, and reloading one every reset under
# `randomize_track` would dominate the step budget.
_TRACK_CACHE: Dict[Tuple[str, float], Track] = {}


def _wrap_pi(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _sane(value: Any, low: float, high: float) -> float:
    """Clamp one action component, mapping NaN to ``low <= 0 <= high`` or ``low``."""
    v = float(value)
    if not math.isfinite(v):
        return 0.0 if low <= 0.0 <= high else low
    if v < low:
        return low
    if v > high:
        return high
    return v


def _get_track(name_or_track: Union[str, Track], spacing: float) -> Track:
    """Load a track by name, reusing the per-process cache."""
    if isinstance(name_or_track, Track):
        return name_or_track
    key = (str(name_or_track), float(spacing))
    track = _TRACK_CACHE.get(key)
    if track is None:
        track = Track.load(str(name_or_track), resample_spacing=float(spacing))
        _TRACK_CACHE[key] = track
    return track


class CarRacingEnv(gym.Env):
    """Drive a configurable car around a configurable circuit.

    Args:
        config: full config dict (see :mod:`car_racing.config`); ``None`` loads
            ``car_racing/config.yaml``.
        track: track name, path, or an already-built :class:`Track`; ``None``
            uses ``cfg["track"]["name"]``.
        render_mode: ``None``, ``"human"`` or ``"rgb_array"``.
        seed: seed used by the first :meth:`reset` that is not given one.
        stuck_min_progress / stuck_time: parking guard - the episode ends
            ("stuck") if forward centreline progress over any ``stuck_time``
            window falls short of ``stuck_min_progress`` metres.
        start_jitter_lateral: metres of lateral spawn jitter when
            ``env.random_start`` is on (0 = spawn on the centreline).
        info_level: ``"full"`` (default) returns the complete contract ``info``
            dict.  ``"lean"`` drops the four renderer-only keys (``telemetry``,
            ``params``, ``lap_times``, ``action``), which more than halves the
            per-step pickle that ``SubprocVecEnv`` pushes through its pipe;
            use it only for training workers that never render.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        track: Optional[Union[str, Track]] = None,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        stuck_min_progress: Optional[float] = None,
        stuck_time: Optional[float] = None,
        start_jitter_lateral: Optional[float] = None,
        info_level: str = "full",
    ) -> None:
        super().__init__()

        if info_level not in ("full", "lean"):
            raise ValueError(f"info_level must be 'full' or 'lean', got {info_level!r}")
        self.info_level = info_level
        self._lean_info = info_level == "lean"

        self.cfg: Dict[str, Any] = config if config is not None else load_config()
        env_cfg = dict(self.cfg.get("env", {}) or {})
        self._reward_cfg = dict(env_cfg.get("reward", {}) or {})
        sim_cfg = dict(self.cfg.get("sim", {}) or {})
        track_cfg = dict(self.cfg.get("track", {}) or {})

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be one of {self.metadata['render_modes']} or None, "
                f"got {render_mode!r}"
            )
        self.render_mode = render_mode

        # ---- sim / episode knobs -------------------------------------------
        # dt floored well above zero: a zero timestep would freeze sim_time, so
        # lap times and the stuck timer would never advance and the episode
        # could only ever end on the step limit.
        self.dt = max(float(sim_cfg.get("dt", 1.0 / 60.0)), 1e-6)
        self.frame_skip = max(1, int(env_cfg.get("frame_skip", 1) or 1))
        self.action_smoothing = float(np.clip(env_cfg.get("action_smoothing", 0.0), 0.0, 0.999))
        self.max_episode_steps = max(1, int(env_cfg.get("max_episode_steps", 4000)))
        self.laps_to_finish = int(env_cfg.get("laps_to_finish", 3))
        self.random_start = bool(env_cfg.get("random_start", True))
        rng_range = env_cfg.get("start_speed_range", [0.0, 0.0])
        if isinstance(rng_range, (int, float)):
            rng_range = [float(rng_range), float(rng_range)]
        elif not rng_range:
            rng_range = [0.0, 0.0]
        lo_v, hi_v = float(rng_range[0]), float(rng_range[-1])
        self.start_speed_range = (min(lo_v, hi_v), max(lo_v, hi_v))
        # Per-instance metadata so a non-60 Hz config records video at the right
        # rate (gymnasium's RecordVideo reads render_fps).
        self.metadata = dict(self.metadata)
        self.metadata["render_fps"] = max(1, int(round(1.0 / (self.dt * self.frame_skip))))
        self.terminate_off_track = bool(self._reward_cfg.get("terminate_off_track", True))
        self.stuck_min_progress = float(
            stuck_min_progress
            if stuck_min_progress is not None
            else env_cfg.get("stuck_min_progress", _STUCK_MIN_PROGRESS)
        )
        self.stuck_time = float(
            stuck_time if stuck_time is not None else env_cfg.get("stuck_time", _STUCK_TIME)
        )
        self.start_jitter_lateral = float(
            start_jitter_lateral
            if start_jitter_lateral is not None
            else env_cfg.get("start_jitter_lateral", 0.0)
        )

        # ---- reward weights --------------------------------------------------
        # Kept as a named dict for introspection and flattened into a tuple for
        # the hot path: step() reads all nine of them on every physics substep,
        # and nine dict lookups per substep is measurable next to the physics.
        self.reward_weights: Dict[str, float] = {
            "progress": float(self._reward_cfg.get("progress", 1.0)),
            "reverse_penalty": float(self._reward_cfg.get("reverse_penalty", 0.0)),
            "centre_penalty": float(self._reward_cfg.get("centre_penalty", 0.0)),
            "time_penalty": float(self._reward_cfg.get("time_penalty", 0.0)),
            "speed_reward": float(self._reward_cfg.get("speed_reward", 0.0)),
            "lap_bonus": float(self._reward_cfg.get("lap_bonus", 0.0)),
            "lap_time_bonus_scale": float(
                self._reward_cfg.get("lap_time_bonus_scale", 0.0)
            ),
            # A zero or negative reference lap time would make the lap bonus
            # infinite/negative, so it is floored rather than trusted.
            "reference_lap_time": max(
                float(self._reward_cfg.get("reference_lap_time", 40.0)), 1e-6
            ),
            "off_track_penalty": float(self._reward_cfg.get("off_track_penalty", 0.0)),
        }
        w = self.reward_weights
        self._weights: Tuple[float, ...] = (
            w["progress"],
            w["reverse_penalty"],
            w["centre_penalty"],
            w["time_penalty"],
            w["speed_reward"],
            w["lap_bonus"],
            w["lap_time_bonus_scale"],
            w["reference_lap_time"],
            w["off_track_penalty"],
        )

        # ---- lidar ----------------------------------------------------------
        self.n_lidar = max(1, int(env_cfg.get("n_lidar", 11)))
        self.lidar_fov = math.radians(float(env_cfg.get("lidar_fov_deg", 180.0)))
        self.lidar_max_range = float(env_cfg.get("lidar_max_range", 80.0))
        if self.n_lidar == 1:
            self._lidar_angles = np.zeros(1, dtype=np.float64)
        else:
            half = 0.5 * self.lidar_fov
            self._lidar_angles = np.linspace(-half, half, self.n_lidar, dtype=np.float64)

        # ---- domain randomisation -------------------------------------------
        dr = dict((self.cfg.get("training", {}) or {}).get("domain_randomization", {}) or {})
        self.domain_randomization = bool(dr.get("enabled", False))
        self.randomize_track = bool(dr.get("randomize_track", False))
        self._dr_params: Dict[str, Tuple[float, float]] = {}
        for key, rng_pair in (dr.get("params", {}) or {}).items():
            try:
                low, high = float(rng_pair[0]), float(rng_pair[-1])
            except (TypeError, IndexError, ValueError):
                warnings.warn(f"ignoring malformed domain_randomization range for {key!r}")
                continue
            if low > high:
                low, high = high, low
            self._dr_params[str(key)] = (low, high)

        # ---- track / car ------------------------------------------------------
        self.resample_spacing = float(track_cfg.get("resample_spacing", 2.0))
        self._track_names: List[str] = Track.available()
        requested = track if track is not None else track_cfg.get("name", "oval")
        self._requested_track = requested
        self.track: Track = _get_track(requested, self.resample_spacing)

        self.base_params = CarParams.from_config(self.cfg)
        self.car: Car = Car.from_config(self.cfg)
        self.params: CarParams = self.base_params
        self._params_dict: Dict[str, float] = self.base_params.to_dict()
        self._param_fields = frozenset(self._params_dict)
        unknown = set(self._dr_params) - self._param_fields
        if unknown:
            warnings.warn(
                "domain_randomization.params lists names that are not CarParams "
                f"fields and will be ignored: {sorted(unknown)}",
                RuntimeWarning,
                stacklevel=2,
            )
            for key in unknown:
                self._dr_params.pop(key, None)
        self._uniform_half: Optional[float] = (
            0.5 * float(self.track.widths[0]) if self.track.uniform_width else None
        )

        # ---- spaces ------------------------------------------------------------
        speed_hi = max(2.0, float(self.base_params.max_speed) / _SPEED_NORM + 0.05)
        low = np.concatenate(
            (
                np.array([0.0, -1.0, -_YAW_CLIP, -1.0, -1.0, -_LATERAL_CLIP, 0.0], dtype=np.float32),
                np.zeros(self.n_lidar, dtype=np.float32),
            )
        )
        high = np.concatenate(
            (
                np.array([speed_hi, 1.0, _YAW_CLIP, 1.0, 1.0, _LATERAL_CLIP, 1.0], dtype=np.float32),
                np.ones(self.n_lidar, dtype=np.float32),
            )
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        # The observation is assembled directly in float32 and clipped against
        # float32 bounds, so the value handed to the policy is exactly the one
        # that was range-checked (a float64 clip followed by a cast could in
        # principle round back outside the Box).
        self._obs_low = low.copy()
        self._obs_high = high.copy()
        self._obs_buf = np.empty(7 + self.n_lidar, dtype=np.float32)

        # Reciprocals of the fixed normalisation constants: division shows up in
        # a profile of a 60 Hz env stepped a few million times.
        self._inv_speed_norm = 1.0 / _SPEED_NORM
        self._inv_yaw_norm = 1.0 / _YAW_NORM
        self._inv_pi = 1.0 / math.pi
        self._inv_lidar_range = 1.0 / max(self.lidar_max_range, 1e-6)
        self._inv_track_length = 1.0 / max(self.track.total_length, 1e-9)

        # ---- episode state ----------------------------------------------------
        self._pending_seed = seed
        self._renderer = None
        self._render_unavailable = False
        self._render_track_id: Optional[int] = None
        self._last_action = np.zeros(3, dtype=np.float32)
        self._reset_episode_state()

    # ------------------------------------------------------------------ helpers
    def _reset_episode_state(self) -> None:
        """Zero every per-episode counter (called by ``__init__`` and ``reset``)."""
        self.elapsed_steps = 0
        self.sim_time = 0.0
        self.lap = 0
        self.lap_times: List[float] = []
        self.last_lap_time: Optional[float] = None
        self.best_lap_time: Optional[float] = None
        self.total_progress_m = 0.0
        # Checkpoints passed since the last start/finish crossing (or since the
        # spawn, on the out-lap).
        self.checkpoints_hit = 0
        self._next_cp = 0
        # True until the first line crossing when the car was spawned away from
        # the line; the lap timer then runs from the spawn but times nothing.
        self.out_lap = False
        self._lap_start_time = 0.0
        self._s = 0.0
        self._lateral = 0.0
        self._index = 0
        self._off_track = False
        self._stuck_anchor_time = 0.0
        self._stuck_anchor_progress = 0.0
        self._last_action = np.zeros(3, dtype=np.float32)
        # Diagnostic: times the centreline projection jumped further than the
        # car could have travelled (only reachable well off the track).
        self.projection_jumps = 0

    def _sample_params(self) -> CarParams:
        """Draw a fresh :class:`CarParams` for this episode."""
        if not (self.domain_randomization and self._dr_params):
            return self.base_params
        draws = {
            key: float(self.np_random.uniform(low, high))
            for key, (low, high) in self._dr_params.items()
        }
        return self.base_params.replace(**draws)

    def _pick_track(self, requested: Optional[Union[str, Track]]) -> Track:
        """Resolve the track for this episode (honouring ``randomize_track``)."""
        if requested is not None:
            return _get_track(requested, self.resample_spacing)
        if self.domain_randomization and self.randomize_track and self._track_names:
            name = self._track_names[int(self.np_random.integers(len(self._track_names)))]
            return _get_track(name, self.resample_spacing)
        return self.track

    def _half_width(self) -> float:
        """Half the track width at the current ``s`` (cheap on uniform tracks)."""
        if self._uniform_half is not None:
            return self._uniform_half
        return 0.5 * float(self.track.width_at(self._s))

    def _lidar(self) -> np.ndarray:
        """Ray distances to the track edges, in metres."""
        st = self.car.state
        return self.track.raycast(
            st.x, st.y, st.heading, self._lidar_angles, max_range=self.lidar_max_range
        )

    def _observe(self) -> np.ndarray:
        """Build the normalised observation vector at the current state."""
        st = self.car.state
        speed = st.speed
        wheelbase = max(float(self.car.p.wheelbase), 1e-3)

        # Kinematic side-slip proxy: yaw rate scaled into a "metres of lateral
        # drift per metre travelled" number, which stays O(1) at every speed.
        lat_proxy = st.yaw_rate * wheelbase / max(speed, 1.0)

        cp = self.track.checkpoints[self._next_cp]
        to_cp = math.atan2(cp[1] - st.y, cp[0] - st.x)
        cp_err = _wrap_pi(to_cp - st.heading)
        # The centreline is resampled every ~2 m, so the vertex heading at the
        # nearest index is the tangent to well under a degree - and it is a
        # array lookup instead of an interpolation, on the hot path.
        tangent_err = _wrap_pi(float(self.track.headings[self._index]) - st.heading)

        half_width = max(self._half_width(), 1e-6)

        obs = self._obs_buf
        obs[0] = speed * self._inv_speed_norm
        obs[1] = -1.0 if lat_proxy < -1.0 else (1.0 if lat_proxy > 1.0 else lat_proxy)
        obs[2] = st.yaw_rate * self._inv_yaw_norm
        obs[3] = cp_err * self._inv_pi
        obs[4] = tangent_err * self._inv_pi
        obs[5] = self._lateral / half_width
        obs[6] = (self._s * self._inv_track_length) % 1.0
        np.multiply(self._lidar(), self._inv_lidar_range, out=obs[7:], casting="unsafe")

        if not np.all(np.isfinite(obs)):
            bad = np.flatnonzero(~np.isfinite(obs))
            raise RuntimeError(
                f"non-finite observation at indices {bad.tolist()}: {obs[bad].tolist()} "
                f"(state x={st.x}, y={st.y}, heading={st.heading}, speed={st.speed}, "
                f"yaw_rate={st.yaw_rate})"
            )
        # A fresh array every call: SB3 buffers keep references to the obs it is
        # handed, so reusing `self._obs_buf` as the return value would let a
        # later step silently rewrite an already-stored transition.
        return np.clip(obs, self._obs_low, self._obs_high)

    def _info(
        self, extra: Optional[Dict[str, Any]] = None, full: Optional[bool] = None
    ) -> Dict[str, Any]:
        """The binding info dict (renderer + TensorBoard callback read these).

        ``full=True`` forces the complete dict even on a ``info_level="lean"``
        env, which is what :meth:`render` needs.
        """
        info: Dict[str, Any]
        lean = self._lean_info if full is None else not full
        if lean:
            info = {
                "lap": int(self.lap),
                "lap_time": float(self.sim_time - self._lap_start_time),
                "last_lap_time": self.last_lap_time,
                "best_lap_time": self.best_lap_time,
                "progress": float((self._s / self.track.total_length) % 1.0),
                "total_progress_m": float(self.total_progress_m),
                "speed": float(self.car.state.speed),
                "lateral_offset": float(self._lateral),
                "off_track": bool(self._off_track),
                "next_checkpoint": int(self._next_cp),
                "checkpoints_hit": int(self.checkpoints_hit),
                "out_lap": bool(self.out_lap),
                "track_name": self.track.name,
            }
            if extra:
                info.update(extra)
            return info

        info = {
            "lap": int(self.lap),
            "lap_time": float(self.sim_time - self._lap_start_time),
            "last_lap_time": self.last_lap_time,
            "best_lap_time": self.best_lap_time,
            "lap_times": list(self.lap_times),
            "progress": float((self._s / self.track.total_length) % 1.0),
            "total_progress_m": float(self.total_progress_m),
            "speed": float(self.car.state.speed),
            "lateral_offset": float(self._lateral),
            "off_track": bool(self._off_track),
            "next_checkpoint": int(self._next_cp),
            "checkpoints_hit": int(self.checkpoints_hit),
            "out_lap": bool(self.out_lap),
            "telemetry": self.car.telemetry,
            # cached: the params only change on reset, and dataclasses.asdict
            # deep-copies, which is ~15% of a step if done every tick
            "params": dict(self._params_dict),
            "track_name": self.track.name,
            "action": self._last_action.copy(),
        }
        if extra:
            info.update(extra)
        return info

    def _advance_checkpoints(self, s_prev: float, ds: float) -> List[float]:
        """Consume every checkpoint crossed forwards between ``s_prev`` and ``s_prev+ds``.

        Call once per physics substep, after ``sim_time`` has been advanced.
        Returns the lap times of the *timed* laps those crossings completed
        (empty or one entry in practice; the loop is bounded so a huge ``ds``
        cannot spin).  Crossing checkpoint 0 - the start/finish line - on the
        out-lap only ends the out-lap and starts the lap timer.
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
            cp = self._next_cp
            gap = math.fmod(float(cp_s[cp]) - cursor, total)
            if gap <= 0.0:
                gap += total
            if gap > remaining + 1e-9:
                break
            # forward pass over the checkpoint that was due
            remaining -= gap
            cursor = float(cp_s[cp])
            self._next_cp = (cp + 1) % k
            if cp != 0:
                self.checkpoints_hit += 1
                continue

            # Start/finish line.  Because the counter is ordered and every lap
            # starts with checkpoint 1 due, reaching checkpoint 0 off anything
            # but the out-lap means every sector was visited since the last
            # crossing.  The crossing instant is interpolated inside the
            # substep: `ds` metres were covered in `dt` and `remaining` of them
            # lie past the line, so lap times are not quantised to 1/60 s.
            t_cross = self.sim_time - self.dt * (max(remaining, 0.0) / ds)
            if self.out_lap:
                self.out_lap = False
            else:
                laps.append(max(t_cross - self._lap_start_time, 1e-6))
            self._lap_start_time = t_cross
            self.checkpoints_hit = 0
        return laps

    # -------------------------------------------------------------------- gym
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Start a new episode.

        ``options`` may carry ``{"track": name, "start_index": int,
        "start_speed": float, "params": {...}}`` to pin an otherwise random
        reset (used by the evaluation scripts).
        """
        if seed is None and self._pending_seed is not None:
            seed = self._pending_seed
        self._pending_seed = None
        super().reset(seed=seed)

        options = options or {}
        self._reset_episode_state()

        # --- track -----------------------------------------------------------
        self.track = self._pick_track(options.get("track"))
        self._uniform_half = (
            0.5 * float(self.track.widths[0]) if self.track.uniform_width else None
        )
        self._inv_track_length = 1.0 / max(self.track.total_length, 1e-9)

        # --- physics parameters ----------------------------------------------
        params = self._sample_params()
        override = options.get("params")
        if isinstance(override, dict) and override:
            # Only real CarParams *fields* - `hasattr` would happily accept
            # "replace" or "to_dict" and blow up inside dataclasses.replace.
            fields = self._param_fields
            known = {k: float(v) for k, v in override.items() if k in fields}
            if known:
                params = params.replace(**known)
        self.params = params
        self._params_dict = params.to_dict()
        self.car.set_params(params)

        # --- spawn pose --------------------------------------------------------
        start_index = options.get("start_index")
        if start_index is not None:
            x, y, heading = self.track.start_pose(int(start_index))
        elif self.random_start:
            x, y, heading, _idx = self.track.sample_pose(
                self.np_random, jitter_lateral=self.start_jitter_lateral
            )
        else:
            # index 0 of the resampled centreline *is* the start/finish line:
            # Track rotates the loop so that the JSON's start_index lands there.
            x, y, heading = self.track.start_pose()

        speed = options.get("start_speed")
        if speed is None:
            lo, hi = self.start_speed_range
            speed = float(self.np_random.uniform(lo, hi)) if hi > lo else float(lo)
        speed = float(np.clip(speed, 0.0, self.params.max_speed))

        self.car.reset(x=x, y=y, heading=heading, speed=speed)
        self._s, self._lateral, self._index = self.track.project(x, y)
        self._off_track = abs(self._lateral) > 0.5 * float(self.track.width_at(self._s))

        # The first checkpoint due is the one ahead of the spawn sector.  A spawn
        # away from the start/finish line is an untimed out-lap until the car
        # reaches the line, so every timed lap runs line to line.  A spawn on
        # the line is timed from t = 0; the line counts as just crossed even
        # when the spawn sits a hair *behind* it (checkpoint 1 due, not 0), so
        # that first lap is never shorter than a lap minus _ON_LINE_TOL.
        k = self.track.n_checkpoints
        line_gap = self.track.progress_delta(float(self.track.checkpoint_s[0]), self._s)
        if abs(line_gap) < _ON_LINE_TOL:
            self._next_cp = 1 % k
            self.out_lap = False
        else:
            sector = self.track.checkpoint_index_for_s(self._s)
            self._next_cp = (sector + 1) % k
            self.out_lap = True

        obs = self._observe()
        return obs, self._info()

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply one (optionally smoothed, optionally repeated) action."""
        act = np.asarray(action, dtype=np.float64).ravel()
        if act.size != 3:
            raise ValueError(f"action must have 3 entries [steer, throttle, brake], got {act.size}")
        # Scalar sanitising: a 3-element np.clip/nan_to_num pair costs more than
        # the whole checkpoint bookkeeping, and this runs every single step.
        steer = _sane(act[0], -1.0, 1.0)
        throttle = _sane(act[1], 0.0, 1.0)
        brake = _sane(act[2], 0.0, 1.0)

        if self.action_smoothing > 0.0:
            a = self.action_smoothing
            b = 1.0 - a
            prev = self._last_action
            steer = a * float(prev[0]) + b * steer
            throttle = a * float(prev[1]) + b * throttle
            brake = a * float(prev[2]) + b * brake
        self._last_action = np.array([steer, throttle, brake], dtype=np.float32)

        (
            w_progress,
            w_reverse,
            w_centre,
            w_time,
            w_speed,
            lap_bonus,
            lap_scale,
            ref_lap,
            off_penalty,
        ) = self._weights

        reward = 0.0
        terminated = False
        truncated = False
        laps_this_step = 0
        stuck = False
        reason: Optional[str] = None

        for _ in range(self.frame_skip):
            s_prev = self._s
            v_prev = self.car.state.speed
            self.car.step(throttle=throttle, brake=brake, steer=steer, dt=self.dt)
            self.sim_time += self.dt

            st = self.car.state
            self._s, self._lateral, self._index = self.track.project(st.x, st.y)
            ds_true = self.track.progress_delta(s_prev, self._s)
            was_off = self._off_track
            self._off_track = abs(self._lateral) > self._half_width()

            # A car far off the track can project onto a completely different
            # part of the circuit (the far side of a hairpin, the other straight
            # of the oval), which shows up as a 100 m "step" of progress.  Cap
            # |ds| at what the car could physically have covered: the centreline
            # arc can outrun the car by the ratio R/(R - w/2) on the inside of a
            # corner, never by more than ~2x on these circuits.
            ds = ds_true
            ds_cap = 2.5 * max(v_prev, st.speed) * self.dt + 0.25
            if ds > ds_cap:
                ds = ds_cap
                self.projection_jumps += 1
            elif ds < -ds_cap:
                ds = -ds_cap
                self.projection_jumps += 1
            self.total_progress_m += ds

            reward += w_progress * ds
            if ds < 0.0:
                reward -= w_reverse * (-ds)
            reward -= w_centre * abs(self._lateral)
            reward -= w_time
            reward += w_speed * st.speed

            # Checkpoints use the *uncapped* progress while the car is on the
            # track at both ends of the substep.  There the projection is
            # single-valued, but it is not smooth: on the inside of a corner the
            # nearest point of the resampled polyline jumps across each vertex
            # (by ~ lateral * spacing / R), which beats the cap at low speed -
            # and checkpoints sit exactly on vertices, so feeding the capped ds
            # here left the due checkpoint just behind the car, un-credited for
            # a whole lap.  Off the track the cap stays: a projection that
            # teleports to another leg of the circuit must not credit the
            # checkpoints in between.
            cp_ds = ds if (was_off or self._off_track) else ds_true
            for lap_time in self._advance_checkpoints(s_prev, cp_ds):
                self.lap += 1
                self.lap_times.append(lap_time)
                self.last_lap_time = lap_time
                if self.best_lap_time is None or lap_time < self.best_lap_time:
                    self.best_lap_time = lap_time
                reward += lap_bonus + lap_scale * (ref_lap / lap_time)
                laps_this_step += 1

            # --- off track ---------------------------------------------------
            # The penalty is a one-off on *leaving* the track, so with
            # terminate_off_track disabled a car that stays off cannot be
            # charged for it every single step.
            if self._off_track:
                if not was_off:
                    reward -= off_penalty
                if self.terminate_off_track:
                    terminated = True
                    reason = "off_track"

            # --- parked ("stuck") --------------------------------------------
            # No off-track penalty here: parking is a failure to race, not a
            # crash, and double-charging it teaches the agent to crash instead.
            if self.total_progress_m - self._stuck_anchor_progress >= self.stuck_min_progress:
                self._stuck_anchor_time = self.sim_time
                self._stuck_anchor_progress = self.total_progress_m
            elif self.sim_time - self._stuck_anchor_time > self.stuck_time:
                stuck = True
                terminated = True
                if reason is None:
                    reason = "stuck"

            if self.laps_to_finish > 0 and self.lap >= self.laps_to_finish:
                terminated = True
                reason = "laps_finished"

            if terminated:
                break

        self.elapsed_steps += 1
        if not terminated and self.elapsed_steps >= self.max_episode_steps:
            truncated = True
            reason = "time_limit"

        obs = self._observe()
        reward = float(reward)
        if not math.isfinite(reward):
            raise RuntimeError(f"non-finite reward {reward!r} at step {self.elapsed_steps}")

        extra: Dict[str, Any] = {
            "laps_this_step": int(laps_this_step),
            "stuck": bool(stuck),
        }
        if terminated or truncated:
            extra["episode_laps"] = int(self.lap)
            # 0.0 rather than None: SB3's Monitor writes info_keywords straight
            # into a CSV column, and None there breaks the float column.
            extra["episode_best_lap"] = (
                float(self.best_lap_time) if self.best_lap_time is not None else 0.0
            )
            extra["terminal_reason"] = reason or "unknown"
            extra["episode_progress_m"] = float(self.total_progress_m)
            extra["projection_jumps"] = int(self.projection_jumps)
        info = self._info(extra)

        if self.render_mode == "human":
            self.render()

        return obs, reward, bool(terminated), bool(truncated), info

    # ----------------------------------------------------------------- render
    def _ensure_renderer(self):
        """Build the pygame renderer on first use; ``None`` if unavailable."""
        if self._render_unavailable:
            return None
        if self._renderer is not None and self._render_track_id == id(self.track):
            return self._renderer
        if self._renderer is not None:  # the track changed under a live window
            try:
                self._renderer.close()
            except Exception:  # pragma: no cover - a dead window is fine
                pass
            self._renderer = None
        try:
            from ..viz.render import Renderer  # noqa: WPS433 (lazy on purpose)
        except ImportError as exc:
            warnings.warn(
                f"rendering disabled: car_racing.viz.render is unavailable ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            self._render_unavailable = True
            self._renderer = None
            return None
        try:
            # rgb_array only needs pixels: an off-screen surface, never a window
            # (a video-recording or evaluation worker must not pop one open).
            self._renderer = Renderer(
                self.track,
                self.cfg,
                caption=f"car_racing - {self.track.name}",
                display=self.render_mode == "human",
            )
        except Exception as exc:  # no display, no video device, ...
            warnings.warn(
                f"rendering disabled: could not create the renderer ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            self._render_unavailable = True
            self._renderer = None
            return None
        self._render_track_id = id(self.track)
        return self._renderer

    def render(self) -> Union[None, np.ndarray]:
        """Draw a frame (``"human"``) or return an RGB array (``"rgb_array"``)."""
        if self.render_mode is None:
            return None
        renderer = self._ensure_renderer()
        if renderer is None:
            return None
        info = self._info(full=True)
        renderer.draw(self.car.state, self.car.telemetry, info)
        if self.render_mode == "human":
            # Pumping the event queue is not optional on Windows: an unserviced
            # queue makes the OS mark the window as not responding.
            events = renderer.poll_events() or {}
            renderer.tick(int(self.metadata.get("render_fps", 60)))
            if events.get("quit"):
                # The viewer closed the window; keep stepping headless rather
                # than re-opening it on every frame or taking the env down.
                self.close()
                self._render_unavailable = True
            return None
        return renderer.frame()

    def close(self) -> None:
        """Release the render window, if any."""
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # pragma: no cover
                pass
            self._renderer = None
        self._render_track_id = None


def _monitor_filename(monitor_path: str, rank: int) -> str:
    """Per-rank ``Monitor`` file for :func:`make_env` (see its docstring).

    Always returns a name ending in ``monitor.csv``: SB3's ``Monitor`` appends
    ``.monitor.csv`` to any other name, and ``load_results`` only globs
    ``*monitor.csv``.
    """
    from pathlib import Path

    path = Path(monitor_path)
    if path.suffix.lower() != ".csv":
        # A directory - including one with a dot in its name (runs/v1.2),
        # which a "has a suffix, so it is a file" test would hand to every
        # rank as one shared, interleaved CSV.
        path.mkdir(parents=True, exist_ok=True)
        return str(path / f"{rank}.monitor.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    name = path.name
    if name.lower().endswith("monitor.csv"):
        stem = name[: -len("monitor.csv")]  # "train." from train.monitor.csv
    else:
        stem = name[: -len(".csv")] + "."  # "train." from train.csv
    tag = "" if rank == 0 else f"{rank}."
    return str(path.with_name(f"{stem}{tag}monitor.csv"))


def make_env(
    config: Optional[Dict[str, Any]] = None,
    track: Optional[Union[str, Track]] = None,
    rank: int = 0,
    seed: int = 0,
    render_mode: Optional[str] = None,
    monitor_path: Optional[str] = None,
    monitor: bool = True,
    **env_kwargs: Any,
):
    """Return a thunk building a ``Monitor``-wrapped :class:`CarRacingEnv`.

    ``SubprocVecEnv([make_env(cfg, rank=i, seed=s) for i in range(n)])`` is the
    intended use; each worker is seeded ``seed + rank`` so the workers explore
    different episodes.  If stable-baselines3 is not importable the raw env is
    returned, so the thunk still works for plain gymnasium use.

    Args:
        monitor_path: where the ``Monitor`` CSVs go.  A **directory** (created
            if missing) unless it ends in ``.csv``: each rank then writes
            ``<dir>/<rank>.monitor.csv``, SB3's own naming, which
            ``stable_baselines3.common.monitor.load_results`` picks up.  A
            ``.csv`` path names rank 0's file (as ``<stem>.monitor.csv``, the
            suffix SB3 insists on); other ranks get ``<stem>.<rank>.monitor.csv``,
            so parallel workers never share (and clobber) one file.
        monitor: wrap each worker in SB3's ``Monitor`` (the default, and what
            the contract specifies).  Pass ``False`` when the caller intends to
            put a ``VecMonitor`` around the whole vector instead - stacking both
            works but SB3 warns that the per-env statistics are overwritten.
        **env_kwargs: forwarded to :class:`CarRacingEnv` (e.g.
            ``info_level="lean"`` for training workers that never render).
    """

    def _init():
        env = CarRacingEnv(
            config=config,
            track=track,
            render_mode=render_mode,
            seed=seed + rank,
            **env_kwargs,
        )
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        if not monitor:
            return env
        try:
            from stable_baselines3.common.monitor import Monitor
        except ImportError:  # pragma: no cover - SB3 is a hard dep in practice
            return env
        filename = _monitor_filename(monitor_path, rank) if monitor_path else None
        return Monitor(
            env,
            filename=filename,
            info_keywords=("episode_laps", "episode_best_lap"),
        )

    return _init


def _register() -> None:
    """Register ``CarRacing-Circuit-v0`` once, tolerating a re-import."""
    try:
        from gymnasium.envs.registration import register, registry
    except ImportError:  # pragma: no cover
        return
    if ENV_ID in registry:
        return
    try:
        register(
            id=ENV_ID,
            entry_point="car_racing.env.car_env:CarRacingEnv",
            max_episode_steps=None,  # the env truncates itself
            order_enforce=True,
            disable_env_checker=False,
        )
    except Exception:  # pragma: no cover - a duplicate registration is harmless
        pass


_register()
