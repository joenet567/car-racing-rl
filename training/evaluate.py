"""Evaluate a trained policy without rendering, and sweep physics parameters.

    python -m car_racing.training.evaluate --model car_racing/training/models/ppo_racer_final.zip --episodes 10
    python -m car_racing.training.evaluate --sweep bhp=200,400,600 --episodes 3
    python -m car_racing.training.evaluate --baseline --sweep bhp=200,400,800 --track oval

The per-episode table reports laps, best/mean lap time, mean speed, how often
the car left the track and the total (un-normalised) reward, then aggregates.

``--sweep key=v1,v2,...`` re-runs the whole evaluation once per value of a
config leaf and prints a comparison table - the payoff of having the physics in
a config file.  Sweeps are inference only: no training ever happens here.

``--baseline`` drives with the scripted pure-pursuit driver of
:mod:`car_racing.viz.watch` instead of a model (no model file needed).  It
re-reads the physics and the track from the env at the start of every episode,
so domain randomisation and ``--sweep`` values reach its speed planning too -
which makes it a quick way to compare physics setups before training anything.

Timed laps always run start line to start line (a random spawn first drives an
untimed out-lap), but a comparison - above all a sweep - is only fair when every
episode starts the same way, so unless ``--random_start`` (or
``--set env.random_start=...``) is given explicitly this script forces
``env.random_start = false``: every episode starts on the line.  Domain
randomisation is likewise forced off for a sweep, since it would overwrite the
very parameter being swept.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from car_racing.config import (
    REPO_DIR,
    apply_overrides,
    build_arg_parser,
    config_from_args,
    get_path,
    load_yaml,
    resolve_key,
    set_path,
)
from car_racing.env import make_env
# train.py writes the VecNormalize statistics, so it owns their naming
# convention; the lookup is imported rather than duplicated here.
from car_racing.training.train import explicit_cli_keys, find_vecnormalize, pin_cli_physics

# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------

# Reason recorded for an episode cut short by --max-steps (the env's own step
# limit reports "time_limit").
MAX_STEPS_REASON = "max_steps"


@dataclass
class EpisodeResult:
    """One evaluation episode."""

    index: int
    track: str
    steps: int
    laps: int
    best_lap: Optional[float]
    mean_lap: Optional[float]
    lap_times: List[float] = field(default_factory=list)
    mean_speed: float = 0.0
    max_speed: float = 0.0
    off_track_events: int = 0
    distance_m: float = 0.0
    total_reward: float = 0.0
    sim_time: float = 0.0  # simulated seconds from reset to the episode's end
    reason: str = "?"
    truncated: bool = False  # ended by a step limit rather than by the race


def aggregate(results: Sequence[EpisodeResult]) -> Dict[str, Any]:
    """Summarise a list of episodes into the numbers worth comparing."""
    if not results:
        return {
            "episodes": 0,
            "laps_total": 0,
            "laps_per_episode": 0.0,
            "best_lap": None,
            "mean_lap": None,
            "mean_speed": 0.0,
            "off_track_per_episode": 0.0,
            "mean_reward": 0.0,
            "mean_distance_m": 0.0,
            "finish_rate": 0.0,
            "truncated": 0,
        }
    laps = [r.laps for r in results]
    all_laps = [t for r in results for t in r.lap_times]
    best = min(all_laps) if all_laps else None
    return {
        "episodes": len(results),
        "laps_total": int(sum(laps)),
        "laps_per_episode": float(np.mean(laps)),
        "best_lap": best,
        "mean_lap": float(np.mean(all_laps)) if all_laps else None,
        "mean_speed": float(np.mean([r.mean_speed for r in results])),
        "off_track_per_episode": float(np.mean([r.off_track_events for r in results])),
        "mean_reward": float(np.mean([r.total_reward for r in results])),
        "mean_distance_m": float(np.mean([r.distance_m for r in results])),
        "finish_rate": float(np.mean([1.0 if r.reason == "laps_finished" else 0.0 for r in results])),
        "truncated": int(sum(1 for r in results if r.truncated)),
    }


# --------------------------------------------------------------------------
# model discovery / loading
# --------------------------------------------------------------------------


def resolve_path(value: Any, base: Path = REPO_DIR) -> Path:
    """Turn a (possibly repo-relative) config path into an absolute ``Path``."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path)


def find_default_model(save_dir: Path, run_name: Optional[str]) -> Tuple[Optional[Path], str]:
    """The model to evaluate when ``--model`` is not given; returns ``(path, why)``.

    Delegates to :func:`car_racing.viz.watch.discover_model` so ``evaluate`` and
    ``watch`` always pick the same file: best evaluated policy, then final, then
    the newest checkpoint of ``run_name``.  Newest-by-mtime would grab a
    half-trained checkpoint whenever one was written after the finished model.
    Imported lazily because the viz package pulls in pygame.
    """
    from ..viz.watch import discover_model

    return discover_model(save_dir, run_name)


# --------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------


class BaselineDriverPolicy:
    """Run :class:`car_racing.viz.watch.PurePursuitDriver` through the eval loop.

    That driver steers from the car state and plans its speed from the track
    geometry and the car's grip, so it needs the env itself, not the
    observation: :func:`run_episodes` calls :meth:`begin_episode` after every
    reset and :meth:`act_from_env` every step.  ``begin_episode`` re-reads
    ``env.params`` and ``env.track`` - with domain randomisation those change
    on every reset, and in a sweep each value builds a new env, and a driver
    planning with stale grip or power would brake for the wrong car.
    """

    label = "scripted pure-pursuit baseline (car_racing.viz.watch.PurePursuitDriver)"

    def __init__(self) -> None:
        self._driver = None

    def begin_episode(self, env: Any) -> None:
        """Adopt the physics and circuit of the episode that just started."""
        if self._driver is None:
            # Imported late: watch pulls in pygame, which a model-only
            # evaluation never needs.  Silence pygame's import banner.
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            from car_racing.viz.watch import PurePursuitDriver

            self._driver = PurePursuitDriver(env.track, env.params)
        else:
            self._driver.set_track(env.track)
            self._driver.set_params(env.params)

    def act_from_env(self, env: Any) -> np.ndarray:
        """A ``(1, 3)`` action batch for the single evaluation env."""
        return self._driver.act(env.car.state)[None, :]


def load_policy(model_path: Optional[Path], device: str = "auto"):
    """Load an SB3 PPO policy, or return ``None`` when there is nothing to load."""
    if model_path is None:
        return None
    from stable_baselines3 import PPO

    return PPO.load(str(model_path), device=device)


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------


class _SimClock(gym.Wrapper):
    """Stamp ``info["sim_time"]`` with the env's simulated clock on every step.

    The VecEnv auto-resets the moment an episode ends, so by the time the loop
    sees the terminal ``info`` the env's own ``sim_time`` already reads zero.
    ``info["lap_time"]`` is not a substitute: it restarts at every lap.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["sim_time"] = float(getattr(self.env.unwrapped, "sim_time", 0.0))
        return obs, reward, terminated, truncated, info


def _clocked(thunk):
    """Wrap an env thunk so its env reports ``info["sim_time"]``."""

    def _init():
        return _SimClock(thunk())

    return _init


def build_eval_env(
    cfg: Dict[str, Any],
    track: Optional[str] = None,
    seed: int = 0,
    vecnormalize: Optional[Path] = None,
):
    """A single, non-rendering, ``DummyVecEnv``-wrapped evaluation env."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    venv = DummyVecEnv(
        [_clocked(make_env(config=cfg, track=track, rank=0, seed=seed, info_level="full"))]
    )
    if vecnormalize is not None and vecnormalize.exists():
        venv = VecNormalize.load(str(vecnormalize), venv)
        venv.training = False
        # Raw rewards: the table is meant to be read, not fed to an optimiser.
        venv.norm_reward = False
    return venv


def _single_env(venv) -> Any:
    """The raw ``CarRacingEnv`` inside a single-env ``DummyVecEnv`` stack."""
    base = venv
    while hasattr(base, "venv"):  # VecNormalize and other VecEnv wrappers
        base = base.venv
    envs = getattr(base, "envs", None)
    if not envs:
        raise TypeError("a policy that drives from the env state needs an in-process DummyVecEnv")
    return envs[0].unwrapped


def run_episodes(
    policy,
    venv,
    episodes: int = 10,
    deterministic: bool = True,
    max_steps: Optional[int] = None,
    verbose: bool = True,
) -> List[EpisodeResult]:
    """Roll out ``episodes`` episodes and return one record each.

    ``max_steps`` caps the agent decisions of *each* episode.  An episode that
    hits it is cut short, recorded with ``reason="max_steps"`` and
    ``truncated=True``, and the env is reset for the next one - it is never
    silently dropped, because a policy that circles forever is exactly the
    kind worth seeing in the table.
    """
    results: List[EpisodeResult] = []
    needs_raw = bool(getattr(policy, "needs_raw_obs", False))
    env_driven = hasattr(policy, "act_from_env")
    raw_env = _single_env(venv) if env_driven else None
    cap = int(max_steps) if max_steps is not None and int(max_steps) > 0 else None

    obs = venv.reset()
    if env_driven:
        policy.begin_episode(raw_env)

    steps = 0
    speed_sum = 0.0
    speed_max = 0.0
    reward_sum = 0.0
    off_events = 0
    was_off = False

    while len(results) < episodes:
        if env_driven:
            action = policy.act_from_env(raw_env)
        else:
            policy_obs = obs
            if needs_raw and hasattr(venv, "get_original_obs"):
                policy_obs = venv.get_original_obs()
            action, _ = policy.predict(policy_obs, deterministic=deterministic)
        obs, rewards, dones, infos = venv.step(action)
        steps += 1

        info = infos[0] if infos else {}
        reward_sum += float(np.asarray(rewards).ravel()[0])
        speed = float(info.get("speed", 0.0) or 0.0)
        speed_sum += speed
        speed_max = max(speed_max, speed)
        off = bool(info.get("off_track", False))
        if off and not was_off:
            off_events += 1
        was_off = off

        done = bool(np.asarray(dones).ravel()[0])
        capped = not done and cap is not None and steps >= cap
        if not (done or capped):
            continue

        lap_times = [float(t) for t in (info.get("lap_times") or [])]
        episode_stats = info.get("episode") if done else None
        total_reward = (
            float(episode_stats["r"])
            if isinstance(episode_stats, dict) and "r" in episode_stats
            else reward_sum
        )
        ep_steps = (
            int(episode_stats["l"])
            if isinstance(episode_stats, dict) and "l" in episode_stats
            else steps
        )
        reason = str(info.get("terminal_reason", "?")) if done else MAX_STEPS_REASON
        result = EpisodeResult(
            index=len(results) + 1,
            track=str(info.get("track_name", "?")),
            steps=ep_steps,
            laps=int(info.get("episode_laps", info.get("lap", 0)) or 0),
            best_lap=min(lap_times) if lap_times else None,
            mean_lap=float(np.mean(lap_times)) if lap_times else None,
            lap_times=lap_times,
            mean_speed=speed_sum / max(1, steps),
            max_speed=speed_max,
            off_track_events=off_events,
            distance_m=float(
                info.get("episode_progress_m", info.get("total_progress_m", 0.0)) or 0.0
            ),
            total_reward=total_reward,
            sim_time=float(info.get("sim_time", 0.0) or 0.0),
            reason=reason,
            truncated=capped or bool(info.get("TimeLimit.truncated", False)) or reason == "time_limit",
        )
        results.append(result)
        if verbose:
            print(f"  {format_row(result)}")

        if capped:
            # The VecEnv only auto-resets on done; a capped episode is still
            # live, so start the next one by hand.
            obs = venv.reset()
        if env_driven and len(results) < episodes:
            policy.begin_episode(raw_env)
        steps = 0
        speed_sum = 0.0
        speed_max = 0.0
        reward_sum = 0.0
        off_events = 0
        was_off = False
    return results


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

_HEADER = (
    f"{'ep':>3} {'track':<12} {'steps':>6} {'laps':>5} {'best lap':>9} "
    f"{'mean lap':>9} {'mean v':>8} {'max v':>7} {'off':>4} {'dist m':>9} "
    f"{'reward':>10}  {'ended':<13}"
)


def _fmt(value: Optional[float], spec: str = "8.2f", dash: str = "-") -> str:
    width = int(spec.split(".")[0])
    if value is None:
        return f"{dash:>{width}}"
    return f"{value:{spec}}"


def format_row(r: EpisodeResult) -> str:
    """One line of the per-episode table."""
    return (
        f"{r.index:>3} {r.track:<12} {r.steps:>6} {r.laps:>5} "
        f"{_fmt(r.best_lap, '9.2f')} {_fmt(r.mean_lap, '9.2f')} "
        f"{r.mean_speed:>8.2f} {r.max_speed:>7.2f} {r.off_track_events:>4} "
        f"{r.distance_m:>9.1f} {r.total_reward:>10.1f}  {r.reason:<13}"
    )


def print_table(results: Sequence[EpisodeResult], title: str = "") -> Dict[str, Any]:
    """Print the per-episode table plus the aggregate block; return the aggregate."""
    if title:
        print(title)
    print(_HEADER)
    print("-" * len(_HEADER))
    for r in results:
        print(format_row(r))
    stats = aggregate(results)
    best = f"{stats['best_lap']:.2f}" if stats["best_lap"] else "-"
    mean = f"{stats['mean_lap']:.2f}" if stats["mean_lap"] else "-"
    print("-" * len(_HEADER))
    print(
        f"  episodes {stats['episodes']}   laps {stats['laps_total']} "
        f"({stats['laps_per_episode']:.2f}/ep)   "
        f"best lap {best} s   mean lap {mean} s"
    )
    print(
        f"  mean speed {stats['mean_speed']:.2f} m/s "
        f"({stats['mean_speed'] * 3.6:.1f} km/h)   "
        f"off-track {stats['off_track_per_episode']:.2f}/ep   "
        f"mean distance {stats['mean_distance_m']:.0f} m   "
        f"mean reward {stats['mean_reward']:.1f}   "
        f"finished {stats['finish_rate'] * 100:.0f}%"
    )
    if any(r.reason == MAX_STEPS_REASON for r in results):
        print(f"  '{MAX_STEPS_REASON}' = cut short by --max-steps (truncated, not finished)")
    return stats


_SWEEP_HEADER = (
    f"{'value':>12} {'laps/ep':>8} {'best lap':>9} {'mean lap':>9} "
    f"{'mean v':>8} {'off/ep':>7} {'dist m':>9} {'reward':>10} {'finish':>7}"
)


def print_comparison(key: str, rows: Sequence[Tuple[Any, Dict[str, Any]]]) -> None:
    """Print the sweep comparison table."""
    print()
    print(f"sweep of {key}")
    print(_SWEEP_HEADER)
    print("-" * len(_SWEEP_HEADER))
    for value, stats in rows:
        best = f"{stats['best_lap']:9.2f}" if stats["best_lap"] else f"{'-':>9}"
        mean = f"{stats['mean_lap']:9.2f}" if stats["mean_lap"] else f"{'-':>9}"
        print(
            f"{str(value):>12} {stats['laps_per_episode']:>8.2f} {best} {mean} "
            f"{stats['mean_speed']:>8.2f} {stats['off_track_per_episode']:>7.2f} "
            f"{stats['mean_distance_m']:>9.1f} {stats['mean_reward']:>10.1f} "
            f"{stats['finish_rate'] * 100:>6.0f}%"
        )
    print("-" * len(_SWEEP_HEADER))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_sweep(spec: str) -> Tuple[str, List[str]]:
    """``"bhp=200,400,600"`` -> ``("bhp", ["200", "400", "600"])``."""
    if "=" not in spec:
        raise ValueError(f"--sweep expects key=v1,v2,... got {spec!r}")
    key, raw = spec.split("=", 1)
    values = [v.strip() for v in raw.split(",") if v.strip()]
    if not values:
        raise ValueError(f"--sweep {spec!r} lists no values")
    return key.strip(), values


def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the evaluation-specific flags."""
    parser = build_arg_parser("evaluate a trained racing policy")
    group = parser.add_argument_group("evaluation script")
    group.add_argument("--model", default=None, metavar="PATH", help="policy .zip (default: the run's best, then final, then newest checkpoint - same as watch)")
    group.add_argument("--episodes", type=int, default=10, metavar="N", help="episodes per configuration")
    group.add_argument("--track", default=None, metavar="NAME", help="track to evaluate on (shorthand for --track.name)")
    group.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        default=True,
        help="use the mean action (default)",
    )
    group.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="sample from the policy distribution instead",
    )
    group.add_argument("--json", default=None, metavar="PATH", help="write the full results as JSON")
    group.add_argument(
        "--sweep",
        default=None,
        metavar="KEY=V1,V2",
        help="re-run the evaluation for each value of a config leaf and compare",
    )
    group.add_argument(
        "--baseline",
        action="store_true",
        help="ignore --model and drive with the scripted pure-pursuit driver from "
        "car_racing.viz.watch (no model needed; follows --sweep and domain "
        "randomisation) - e.g. to compare physics setups before training",
    )
    group.add_argument(
        "--no-vecnormalize",
        dest="use_vecnormalize",
        action="store_false",
        default=True,
        help="do not load the VecNormalize statistics beside the model",
    )
    group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        metavar="N",
        help="per-EPISODE cap on agent decisions (on top of env.max_episode_steps); an "
        "episode that hits it is reported as a truncated 'max_steps' row",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point.  Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    explicit = explicit_cli_keys(args, cfg)

    if args.track:
        set_path(cfg, "track.name", str(args.track))

    # Episodes are only comparable when they all start the same way; honour an
    # explicit --random_start / --env.random_start / --set env.random_start=...
    if "env.random_start" not in explicit and get_path(cfg, "env.random_start", False):
        set_path(cfg, "env.random_start", False)
        print("note: env.random_start forced to false so every episode starts on the line "
              "(pass --random_start true to keep random spawns)")

    # Physics named on the command line must not be re-drawn by domain
    # randomisation (a sweep switches randomisation off altogether below).
    if not args.sweep and get_path(cfg, "training.domain_randomization.enabled", False):
        _, pinned = pin_cli_physics(cfg, load_yaml(getattr(args, "config", None)), explicit)
        if pinned:
            print("note: pinned by CLI despite domain randomisation: "
                  + "  ".join(f"{k}={v}" for k, v in pinned.items()))

    save_dir = resolve_path(get_path(cfg, "training.save_dir", "car_racing/training/models"))
    device = str(get_path(cfg, "training.device", "auto") or "auto")
    seed = int(get_path(cfg, "training.seed", 0) or 0)

    model_path: Optional[Path] = None
    if not args.baseline:
        if args.model:
            model_path = Path(args.model).expanduser()
        else:
            model_path, why = find_default_model(
                save_dir, get_path(cfg, "training.run_name", None))
            if model_path is not None:
                print(f"model: {model_path}  ({why})")
        if args.model and model_path is not None and not model_path.is_absolute():
            model_path = resolve_path(model_path)
        if model_path is not None and not model_path.exists():
            print(f"[error] model not found: {model_path}", file=sys.stderr)
            return 2

    vecnorm_path: Optional[Path] = None
    if model_path is not None and args.use_vecnormalize:
        vecnorm_path = find_vecnormalize(model_path)

    policy = load_policy(model_path, device=device) if model_path is not None else None
    if policy is None:
        if not args.baseline:
            print("[warn] no trained model found - falling back to the scripted baseline driver")
        policy = BaselineDriverPolicy()
        vecnorm_path = None
        label = BaselineDriverPolicy.label
    else:
        label = str(model_path)
    baseline = isinstance(policy, BaselineDriverPolicy)

    print("=" * 110)
    print(f"  evaluating: {label}")
    print(f"  track     : {get_path(cfg, 'track.name')}   episodes: {args.episodes}   "
          + ("scripted" if baseline else ("deterministic" if args.deterministic else "stochastic"))
          + (f"   max {args.max_steps} steps/episode" if args.max_steps else "")
          + ("   spawn: random (out-lap first)" if get_path(cfg, "env.random_start", False)
             else "   spawn: on the start line"))
    if vecnorm_path:
        print(f"  vecnorm   : {vecnorm_path}")
    elif model_path is not None:
        print("  vecnorm   : none found (assuming the policy was trained on raw observations)")
    print("=" * 110)

    payload: Dict[str, Any] = {
        "model": str(model_path) if model_path else None,
        "baseline": baseline,
        "vecnormalize": str(vecnorm_path) if vecnorm_path else None,
        "track": get_path(cfg, "track.name"),
        "episodes": int(args.episodes),
        "deterministic": bool(args.deterministic),
        "max_steps_per_episode": args.max_steps,
    }
    t0 = time.perf_counter()

    # track=None everywhere below: cfg already carries --track, and passing it
    # separately would override a --sweep of track.name.
    if args.sweep:
        try:
            key, values = parse_sweep(args.sweep)
            dotted = resolve_key(cfg, key)
        except (ValueError, KeyError) as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 2
        if get_path(cfg, "training.domain_randomization.enabled", False):
            print("note: domain randomisation forced off for the sweep (it would overwrite the swept value)")
        rows: List[Tuple[Any, Dict[str, Any]]] = []
        runs: List[Dict[str, Any]] = []
        for value in values:
            sweep_cfg = copy.deepcopy(cfg)
            set_path(sweep_cfg, "training.domain_randomization.enabled", False)
            apply_overrides(sweep_cfg, {dotted: value})
            effective = get_path(sweep_cfg, dotted)
            print()
            print(f"--- {dotted} = {effective} " + "-" * max(0, 60 - len(dotted)))
            venv = build_eval_env(sweep_cfg, seed=seed, vecnormalize=vecnorm_path)
            try:
                results = run_episodes(
                    policy,
                    venv,
                    episodes=args.episodes,
                    deterministic=args.deterministic,
                    max_steps=args.max_steps,
                    verbose=False,
                )
            finally:
                venv.close()
            stats = print_table(results)
            rows.append((effective, stats))
            runs.append(
                {
                    "value": effective,
                    "aggregate": stats,
                    "episodes": [asdict(r) for r in results],
                }
            )
        print_comparison(dotted, rows)
        payload["sweep"] = {"key": dotted, "runs": runs}
    else:
        venv = build_eval_env(cfg, seed=seed, vecnormalize=vecnorm_path)
        try:
            results = run_episodes(
                policy,
                venv,
                episodes=args.episodes,
                deterministic=args.deterministic,
                max_steps=args.max_steps,
                verbose=False,
            )
        finally:
            venv.close()
        stats = print_table(results)
        payload["aggregate"] = stats
        payload["episodes_detail"] = [asdict(r) for r in results]

    payload["wall_clock_s"] = time.perf_counter() - t0
    print(f"\nevaluation took {payload['wall_clock_s']:.1f} s")

    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=float)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
