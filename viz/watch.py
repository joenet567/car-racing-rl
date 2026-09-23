"""Watch a trained policy race -- or, with no model, a scripted baseline.

    python -m car_racing.viz.watch --model car_racing/training/models/ppo_racer_final.zip
    python -m car_racing.viz.watch --track grand_prix --episodes 3 --record laps.mp4

With no ``--model`` the run named ``training.run_name`` is looked up under
``training.save_dir``, preferring the best evaluated policy
(``<run>_best/best_model.zip``), then the final one (``<run>_final.zip``), then
the newest periodic checkpoint (``<run>_<N>_steps.zip``); the choice is
printed.  If there is no model at all -- which is the normal state of the
project before the first training run -- the script falls back to a scripted
pure-pursuit driver and says so on screen, so the visualisation is always
demonstrable.

The ``VecNormalize`` statistics that belong to the model are located with the
trainer's own :func:`car_racing.training.train.find_vecnormalize` (so every
naming convention training writes is understood) and applied to the
observations only, with ``training=False``: a policy trained on normalised
observations drives like a drunk without them, so when they are missing and
``training.normalize`` is on, the script says so loudly on the console and on
screen.

``--track NAME`` pins the circuit, overriding
``training.domain_randomization.randomize_track``.  Playback runs at the env's
decision rate, ``1 / (sim.dt * env.frame_skip)`` steps per second, which is
real time (30 fps at the shipped config); ``--record`` uses the same rate.

Every ``config.yaml`` leaf is a flag here too (``--bhp 600 --friction_coefficient
0.8``), which is the quickest way to see how a policy copes with a car it was
not trained on.
"""

from __future__ import annotations

import argparse
import math
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import (
    DEFAULT_CONFIG_PATH,
    REPO_DIR,
    build_arg_parser,
    config_from_args,
    describe_overrides,
    get_path,
    load_yaml,
    set_path,
)
from ..env.car_env import CarRacingEnv
from ..env.track import Track
from ..physics.car import CarParams
from .render import Renderer

__all__ = ["PurePursuitDriver", "discover_model", "find_model", "load_vecnormalize", "main"]

G = 9.80665


# --------------------------------------------------------------------------
# scripted baseline
# --------------------------------------------------------------------------
class PurePursuitDriver:
    """A geometric baseline driver: pure pursuit plus a grip-aware speed plan.

    Steering aims at a point ``lookahead`` metres along the centreline and uses
    the standard pure-pursuit law ``delta = atan2(2 L sin(alpha), Ld)``.  The
    speed target is the minimum, over a window of the circuit ahead, of the
    corner speed ``sqrt(margin * a_lat_max * R)`` propagated backwards through
    the available braking deceleration -- which is what makes it brake *before*
    the corner instead of in it.

    It exists so the renderer (and the whole pipeline) can be demonstrated with
    no trained model, and as a reference lap time to beat.
    """

    def __init__(
        self,
        track: Track,
        params: CarParams,
        margin: float = 0.80,
        lookahead_min: float = 9.0,
        lookahead_gain: float = 0.85,
        lookahead_max: float = 42.0,
        horizon: float = 280.0,
        brake_fraction: float = 0.55,
    ) -> None:
        self.track = track
        self.params = params
        self.margin = float(margin)
        self.lookahead_min = float(lookahead_min)
        self.lookahead_gain = float(lookahead_gain)
        self.lookahead_max = float(lookahead_max)
        self.horizon = float(horizon)
        self.brake_fraction = float(brake_fraction)
        self.target: Optional[Tuple[float, float]] = None
        self.target_speed = 0.0
        # Sample the circuit ahead every ~5 m; finer buys nothing at these radii.
        self._offsets = np.arange(0.0, self.horizon, 5.0)

    def set_track(self, track: Track) -> None:
        """Follow a different circuit (domain randomisation switches tracks)."""
        self.track = track

    def set_params(self, params: CarParams) -> None:
        """Adopt new physics (domain randomisation resamples every episode)."""
        self.params = params

    def plan_speed(self, s: float, speed: float) -> float:
        """Speed target at arclength ``s``, limited by the corners ahead."""
        p = self.params
        # Grip available now.  Downforce makes this speed-dependent, so it is
        # evaluated at the current speed and left there: iterating to a fixed
        # point changes the answer by a few percent and costs a loop per step.
        a_lat = p.grip_at(speed) / max(p.mass, 1e-6)
        # Only a fraction of the circle is available for braking, because the
        # car is usually still turning while it slows, and whichever
        # sim.grip_allocation is in force, braking and cornering draw on the
        # same circle -- a car that arrives too fast cannot brake its way out.
        # Planning with a pessimistic decel means braking starts early enough
        # that the corner is never entered over the limit.
        a_brake = min(p.max_brake_decel, max(self.brake_fraction * a_lat, 1.0))

        total = self.track.total_length
        s_ahead = (s + self._offsets) % total
        kappa = np.array([abs(self.track.curvature_at(float(v))) for v in s_ahead])
        radius = 1.0 / np.maximum(kappa, 1e-6)
        v_corner = np.sqrt(np.maximum(self.margin * a_lat * radius, 0.0))
        # Braking distance: how fast may I be *here* and still make that corner?
        v_allowed = np.sqrt(v_corner ** 2 + 2.0 * max(a_brake, 0.1) * self._offsets)
        return float(min(np.min(v_allowed), p.max_speed))

    def act(self, state: Any) -> np.ndarray:
        """``[steer, throttle, brake]`` for the current car state."""
        p = self.params
        x, y = float(state.x), float(state.y)
        heading = float(state.heading)
        speed = max(float(state.speed), 0.0)

        s, _lateral, _idx = self.track.project(x, y)
        lookahead = float(np.clip(
            self.lookahead_min + self.lookahead_gain * speed,
            self.lookahead_min, self.lookahead_max,
        ))
        aim = self.track.point_at((s + lookahead) % self.track.total_length)
        self.target = (float(aim[0]), float(aim[1]))

        dx, dy = aim[0] - x, aim[1] - y
        dist = max(math.hypot(dx, dy), 1e-3)
        alpha = math.atan2(dy, dx) - heading
        alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi
        delta = math.atan2(2.0 * p.wheelbase * math.sin(alpha), dist)
        steer = float(np.clip(delta / max(p.max_steer_rad, 1e-6), -1.0, 1.0))

        target = self.plan_speed(s, speed)
        self.target_speed = target
        error = target - speed
        if error >= 0.0:
            throttle = float(np.clip(0.25 + 0.5 * error, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-0.35 * error, 0.0, 1.0))
        # Shedding throttle at big steering angles keeps the friction circle for
        # the front axle; without it the car understeers out of slow corners.
        throttle *= float(np.clip(1.0 - 0.55 * abs(steer), 0.25, 1.0))
        return np.array([steer, throttle, brake], dtype=np.float32)


# --------------------------------------------------------------------------
# model discovery
# --------------------------------------------------------------------------
def _is_model_zip(path: Path) -> bool:
    """A model archive, not a VecNormalize pickle that happens to be zipped."""
    return path.suffix.lower() == ".zip" and "vecnormalize" not in path.name.lower()


def _checkpoint_steps(path: Path, run_name: str) -> int:
    """``N`` from ``<run>_<N>_steps.zip`` (CheckpointCallback's naming), else -1."""
    middle = path.stem[len(run_name) + 1:-len("_steps")]
    return int(middle) if middle.isdigit() else -1


def discover_model(root: Any, run_name: Optional[str] = None) -> Tuple[Optional[Path], str]:
    """Pick the model to watch in ``root``; returns ``(path, why)``.

    Preference, for the run ``run_name``: the best evaluated policy
    (``<run>_best/best_model.zip``), then the final one (``<run>_final.zip``),
    then the newest periodic checkpoint (highest ``N`` in
    ``<run>_<N>_steps.zip``).  Only when the run left none of those is the
    newest model zip anywhere under ``root`` used -- plain "newest file" used
    to pick a half-trained checkpoint over the finished model whenever the
    checkpoint was written last.
    """
    root = Path(root)
    if not root.is_dir():
        return None, "no such directory"
    if run_name:
        best = root / f"{run_name}_best" / "best_model.zip"
        if best.is_file():
            return best, "best evaluated policy"
        final = root / f"{run_name}_final.zip"
        if final.is_file():
            return final, "final policy (no best-model folder)"
        checkpoints = [
            p for p in root.glob(f"{run_name}_*_steps.zip")
            if _checkpoint_steps(p, run_name) >= 0
        ]
        if checkpoints:
            newest = max(checkpoints, key=lambda p: (_checkpoint_steps(p, run_name),
                                                     p.stat().st_mtime))
            return newest, (f"newest checkpoint, {_checkpoint_steps(newest, run_name):,} "
                            "steps (no best or final model)")
    candidates = [p for p in root.rglob("*.zip") if _is_model_zip(p)]
    if not candidates:
        return None, "no model zips"
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return newest, (f"newest zip (nothing named for run {run_name!r})" if run_name
                    else "newest zip")


def find_model(save_dir: Any, explicit: Optional[str] = None,
               run_name: Optional[str] = None) -> Optional[Path]:
    """Locate a model: ``explicit`` (a file, or a directory to search) if given,
    else the preferred model of ``run_name`` under ``save_dir`` (see
    :func:`discover_model`)."""
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            return discover_model(path, run_name)[0]
        if path.exists():
            return path
        with_suffix = path.with_suffix(".zip")
        return with_suffix if with_suffix.exists() else None
    return discover_model(save_dir, run_name)[0]


def load_vecnormalize(model_path: Path) -> Optional[Any]:
    """Load the VecNormalize statistics that belong to ``model_path``, if any.

    The file is located by the trainer's own ``find_vecnormalize``, so every
    convention training writes is understood -- including the
    ``<run>_vecnormalize_<N>_steps.pkl`` beside each checkpoint, which a local
    copy of the rules used to miss.  It is unpickled directly rather than via
    ``VecNormalize.load``: only ``normalize_obs`` is needed here and that
    avoids building a throwaway vectorised env just to satisfy the loader.
    """
    try:  # lazy: keeps `import car_racing.viz.watch` light
        from ..training.train import find_vecnormalize
    except Exception as exc:  # pragma: no cover - a broken training package
        warnings.warn(f"cannot import car_racing.training.train ({exc}); "
                      "no observation statistics", RuntimeWarning)
        return None
    candidate = find_vecnormalize(Path(model_path))
    if candidate is None:
        return None
    try:
        with open(candidate, "rb") as handle:
            stats = pickle.load(handle)
    except Exception as exc:  # corrupt or foreign pickle
        warnings.warn(f"could not load {candidate}: {exc}", RuntimeWarning)
        return None
    if not hasattr(stats, "normalize_obs"):
        warnings.warn(f"{candidate} is not a VecNormalize pickle", RuntimeWarning)
        return None
    stats.training = False
    stats.norm_reward = False
    print(f"[watch] observation normalisation from {candidate}")
    return stats


# --------------------------------------------------------------------------
# recording
# --------------------------------------------------------------------------
class _FrameWriter:
    """mp4 via imageio when it is importable, a folder of PNGs otherwise."""

    def __init__(self, path: Any, fps: float = 60.0) -> None:
        self.path = Path(path)
        self.fps = float(fps)
        self.count = 0
        self._writer = None
        self._png_dir: Optional[Path] = None
        try:
            import imageio.v2 as imageio  # type: ignore
        except ImportError:
            try:
                import imageio  # type: ignore
            except ImportError:
                imageio = None  # type: ignore
        if imageio is None:
            warnings.warn(
                "imageio is not installed: recording individual PNG frames instead "
                "of an mp4 (pip install imageio imageio-ffmpeg for video)",
                RuntimeWarning,
            )
            self._start_pngs()
            return
        try:
            self._writer = imageio.get_writer(str(self.path), fps=self.fps)
        except Exception as exc:  # ffmpeg plugin missing, bad extension, ...
            warnings.warn(f"imageio could not open {self.path} ({exc}); writing PNGs",
                          RuntimeWarning)
            self._start_pngs()

    def _start_pngs(self) -> None:
        self._png_dir = self.path.with_suffix("")
        self._png_dir.mkdir(parents=True, exist_ok=True)

    def append(self, frame: np.ndarray) -> None:
        """Add one RGB frame."""
        if self._writer is not None:
            self._writer.append_data(frame)
        elif self._png_dir is not None:
            import pygame

            surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
            pygame.image.save(surf, str(self._png_dir / f"frame_{self.count:05d}.png"))
        self.count += 1

    def close(self) -> str:
        """Finish the file and return where it went."""
        if self._writer is not None:
            self._writer.close()
            return str(self.path)
        return str(self._png_dir) if self._png_dir else ""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the watch-specific flags."""
    parser = build_arg_parser(description="Watch a trained policy (or the baseline) race.")
    parser.add_argument("--model", default=None, metavar="PATH",
                        help="model .zip or a directory to search (default: the "
                             "training.run_name best model, else final, else newest "
                             "checkpoint, under training.save_dir)")
    parser.add_argument("--episodes", type=int, default=1, metavar="N",
                        help="episodes to watch")
    parser.add_argument("--track", default=None, metavar="NAME",
                        help="track stem or path (default: config track.name); "
                             "disables domain_randomization.randomize_track")
    parser.add_argument("--record", default=None, metavar="PATH",
                        help="write the frames to an mp4 (needs imageio) or a PNG folder")
    parser.add_argument("--baseline", action="store_true",
                        help="ignore any trained model and drive the scripted baseline")
    parser.add_argument("--no-display", action="store_true",
                        help="render off-screen (useful with --record on a headless box)")
    parser.add_argument("--max-steps", type=int, default=0, metavar="N",
                        help="stop an episode after N steps (0 = the env's own limit)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--deterministic", dest="deterministic", action="store_true",
                       default=True, help="greedy actions (default)")
    group.add_argument("--stochastic", dest="deterministic", action="store_false",
                       help="sample from the policy instead")
    return parser


def _load_policy(args: argparse.Namespace, cfg: Dict[str, Any]) -> Tuple[
    Optional[Any], Optional[Any], Optional[Path]
]:
    """Return ``(model, vecnormalize, path)``; all ``None`` for the baseline."""
    if args.baseline:
        return None, None, None
    tcfg = cfg.get("training", {}) or {}
    save_dir = Path(str(tcfg.get("save_dir", "car_racing/training/models"))).expanduser()
    if not save_dir.is_absolute():
        # Repo-relative, as the trainer resolves it -- not relative to wherever
        # watch happens to be launched from.
        save_dir = REPO_DIR / save_dir
    run_name = str(tcfg.get("run_name", "") or "") or None

    explicit = Path(args.model) if args.model else None
    if explicit is not None and explicit.is_dir():
        path, why = discover_model(explicit, run_name)
    elif explicit is not None:
        path, why = find_model(save_dir, args.model, run_name=run_name), "--model"
    else:
        path, why = discover_model(save_dir, run_name)
    if path is None:
        if args.model:
            print(f"[watch] no model found at {args.model}")
        return None, None, None
    print(f"[watch] chose {path} ({why})")
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        warnings.warn(f"stable-baselines3 unavailable ({exc}); using the baseline",
                      RuntimeWarning)
        return None, None, None
    try:
        # CPU: one small-MLP forward pass per step at 30 Hz gains nothing from
        # a GPU, and "auto" picks CUDA and draws SB3's GPU warning.
        model = PPO.load(str(path), device="cpu")
    except Exception as exc:
        warnings.warn(f"could not load {path} ({exc}); using the baseline", RuntimeWarning)
        return None, None, None
    return model, load_vecnormalize(path), path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``python -m car_racing.viz.watch``."""
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    base = load_yaml(getattr(args, "config", None) or DEFAULT_CONFIG_PATH)

    dr_track = "training.domain_randomization.randomize_track"
    if args.track:
        # The env only honours its constructor track while randomize_track is
        # off; with it on, every reset would draw a random circuit and --track
        # would silently apply to the first frame only.
        if get_path(cfg, dr_track, False):
            print(f"[watch] --track {args.track}: {dr_track} disabled")
        set_path(cfg, dr_track, False)

    model, vec_norm, model_path = _load_policy(args, cfg)
    track_name = args.track or (cfg.get("track", {}) or {}).get("name", "oval")

    env = CarRacingEnv(cfg, track=track_name, render_mode=None, seed=None)
    obs_shape = tuple(env.observation_space.shape)
    if model is not None:
        model_shape = tuple(getattr(model.observation_space, "shape", obs_shape) or ())
        if model_shape != obs_shape:
            print(f"[watch] ERROR: {model_path} expects observations of shape {model_shape} "
                  f"but this config produces {obs_shape} (env.n_lidar differs from "
                  "training?). Refusing to watch it.")
            env.close()
            return 2
    if vec_norm is not None:
        stats_shape = tuple(getattr(getattr(vec_norm, "obs_rms", None), "mean",
                                    np.zeros(obs_shape)).shape)
        if stats_shape != obs_shape:
            print(f"[watch] observation statistics have shape {stats_shape}, the env "
                  f"{obs_shape}: they belong to another run and are ignored")
            vec_norm = None

    warning = None
    normalize = bool(get_path(cfg, "training.normalize", False))
    if model is not None and vec_norm is None and normalize:
        # Not a crash, just a policy driving blind: say so where it will be seen.
        warning = "NO VecNormalize STATS - policy fed raw observations"
        rule = "!" * 78
        print(rule)
        print(f"[watch] WARNING: no VecNormalize statistics found for {model_path}")
        print("[watch]   training.normalize is true, so this policy was trained on normalised")
        print("[watch]   observations and is being fed raw ones: expect it to drive badly.")
        print("[watch]   Keep the .pkl training saved beside the model (vecnormalize.pkl in")
        print("[watch]   the best folder, <run>_vecnormalize[_<N>_steps].pkl in save_dir).")
        print(rule)

    driver = PurePursuitDriver(env.track, env.params)
    renderer = Renderer(
        env.track, cfg,
        caption=f"car_racing - watch - {env.track.name}",
        display=not args.no_display,
    )

    if model is None:
        subtitle = "PURE-PURSUIT BASELINE"
        banner = "NO TRAINED MODEL - scripted baseline driver"
        print("[watch] no model: driving the scripted pure-pursuit baseline")
    else:
        subtitle = (model_path.stem if model_path else "policy")[:34]
        banner = None

    changed = describe_overrides(cfg, base)
    if changed:
        print(f"[watch] overrides: {', '.join(changed)}")
    print(f"[watch] {env.track.summary()}")

    # One env step is sim.dt * frame_skip seconds of simulated time, so ticking
    # (and recording) at this rate plays back in real time.  render.fps played
    # at 2x once frame_skip went to 2.
    step_hz = 1.0 / max(env.dt * env.frame_skip, 1e-6)
    renderer.sample_hz = step_hz
    print(f"[watch] playback {step_hz:.1f} steps/s (real time)")
    recorder = _FrameWriter(args.record, step_hz) if args.record else None

    results: List[Dict[str, Any]] = []
    quit_requested = False
    try:
        for episode in range(max(1, int(args.episodes))):
            obs, info = env.reset()
            # Domain randomisation can swap the circuit and the physics per episode.
            if renderer.track is not env.track:
                renderer.set_track(env.track)
                driver.set_track(env.track)
            driver.set_params(env.params)
            renderer.draw(env.car.state, env.car.telemetry, info,
                          extras={"reset_trail": True, "subtitle": subtitle,
                                  "banner": banner, "warning": warning})

            total_reward = 0.0
            speeds: List[float] = []
            steps = 0
            paused = False
            terminal = "running"
            while True:
                events = renderer.poll_events()
                if events.get("quit"):
                    quit_requested = True
                    break
                if events.get("pause"):
                    paused = not paused
                if events.get("reset"):
                    break

                if not paused:
                    if model is not None:
                        policy_obs = obs
                        if vec_norm is not None:
                            policy_obs = vec_norm.normalize_obs(obs)
                        action, _state = model.predict(policy_obs,
                                                       deterministic=args.deterministic)
                        action = np.asarray(action, dtype=np.float32).ravel()[:3]
                    else:
                        action = driver.act(env.car.state)

                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += float(reward)
                    speeds.append(float(info.get("speed", 0.0)))
                    steps += 1
                else:
                    terminated = truncated = False

                extras = {
                    "subtitle": subtitle,
                    "banner": banner,
                    "warning": warning,
                    "paused": paused,
                    "keys_help": "ESC quit   P pause   R next episode   L lidar   C camera",
                    "lines": [f"EP {episode + 1}/{args.episodes}"
                              f"   REWARD {total_reward:8.1f}"],
                }
                if model is None:
                    extras["target"] = driver.target
                    extras["lines"].append(f"AIM {driver.target_speed * 3.6:6.1f} km/h"
                                           f"   BASELINE")
                renderer.draw(env.car.state, env.car.telemetry, info, extras=extras)
                if recorder is not None:
                    recorder.append(renderer.frame())
                renderer.tick(step_hz)

                if terminated or truncated:
                    terminal = str(info.get("terminal_reason", "done"))
                    break
                if args.max_steps and steps >= args.max_steps:
                    terminal = "max_steps"
                    break

            results.append({
                "episode": episode + 1,
                "laps": int(info.get("lap", 0)),
                "best_lap": info.get("best_lap_time"),
                "lap_times": list(info.get("lap_times", []) or []),
                "reward": total_reward,
                "steps": steps,
                "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
                "progress_m": float(info.get("total_progress_m", 0.0)),
                "terminal": terminal,
            })
            row = results[-1]
            best = row["best_lap"]
            best_text = f"{best:.3f} s" if best else "--"
            print(f"[watch] episode {row['episode']}: {row['laps']} laps, "
                  f"best {best_text}, mean {row['mean_speed'] * 3.6:.1f} km/h, "
                  f"reward {row['reward']:.1f}, {row['steps']} steps, {row['terminal']}")
            if quit_requested:
                break
    finally:
        if recorder is not None:
            print(f"[watch] recorded {recorder.count} frames to {recorder.close()}")
        renderer.close()
        env.close()

    laps = [t for row in results for t in row["lap_times"]]
    if laps:
        print(f"[watch] {len(laps)} laps: best {min(laps):.3f} s, "
              f"mean {sum(laps) / len(laps):.3f} s")
    else:
        print("[watch] no complete laps")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
