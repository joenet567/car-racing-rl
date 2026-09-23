"""Smoke test for the racing environment.  No pytest - this *is* the test.

    python car_racing/scripts/test_env.py          # from the repo root
    python -m car_racing.scripts.test_env
    python car_racing/scripts/test_env.py --bhp 600 --friction_coefficient 0.8

What it checks:

1. the config loads, the env builds, and the observation/action spaces are the
   shapes the contract promises;
2. ``gymnasium.utils.env_checker.check_env`` and SB3's ``check_env`` both pass;
3. 2000 random actions across resets produce no NaN/inf in the observation or
   the reward, never leave the observation Box, and always return real bools
   for ``terminated``/``truncated``;
4. every shipped track runs, and one pass runs with domain randomisation (and
   track randomisation) enabled;
5. the same seed reproduces the same episode;
6. ``make_env`` works inside a ``DummyVecEnv``;
7. stepping throughput, single env and vectorised.

Exit code is 0 only when every check passed; any failure prints a clear reason
and exits 1.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow "python car_racing/scripts/test_env.py": run as a script, sys.path[0]
# is this directory, not the repo root, so car_racing would not be importable.
if __package__ in (None, ""):  # pragma: no cover - only on the script path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from car_racing.config import build_arg_parser, config_from_args, get_path, set_path  # noqa: E402
from car_racing.env import Track  # noqa: E402
from car_racing.env.car_env import CarRacingEnv, make_env  # noqa: E402

TOL = 1e-4  # float32 slack when comparing an observation against its Box


# --------------------------------------------------------------------------
# tiny test harness
# --------------------------------------------------------------------------


def require(condition: Any, message: str) -> None:
    """``assert`` that survives ``python -O``."""
    if not condition:
        raise AssertionError(message)


class Runner:
    """Runs named checks, remembers failures, prints a summary."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.results: List[Tuple[str, bool, str, float]] = []

    def run(self, name: str, fn: Callable[[], Optional[str]]) -> bool:
        print(f"\n>>> {name}")
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            ok = True
        except Exception as exc:  # noqa: BLE001 - a failed check must not stop the run
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        dt = time.perf_counter() - t0
        self.results.append((name, ok, detail, dt))
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}  ({dt:.2f} s)" + (f"  {detail}" if detail else ""))
        return ok

    @property
    def failures(self) -> List[Tuple[str, bool, str, float]]:
        return [r for r in self.results if not r[1]]

    def summary(self) -> int:
        print("\n" + "=" * 78)
        for name, ok, detail, dt in self.results:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<46} {dt:6.2f} s")
            if not ok and detail:
                print(f"        {detail}")
        passed = len(self.results) - len(self.failures)
        print("-" * 78)
        print(f"  {passed}/{len(self.results)} checks passed")
        print("=" * 78)
        return 0 if not self.failures else 1


# --------------------------------------------------------------------------
# shared assertions
# --------------------------------------------------------------------------


def validate_obs(obs: Any, env: CarRacingEnv, where: str) -> None:
    """Every guarantee the contract makes about an observation."""
    space = env.observation_space
    require(isinstance(obs, np.ndarray), f"{where}: obs is {type(obs).__name__}, not ndarray")
    require(obs.dtype == np.float32, f"{where}: obs dtype is {obs.dtype}, expected float32")
    require(obs.shape == space.shape, f"{where}: obs shape {obs.shape} != {space.shape}")
    require(np.all(np.isfinite(obs)), f"{where}: non-finite obs {obs.tolist()}")
    below = obs < space.low - TOL
    above = obs > space.high + TOL
    if np.any(below) or np.any(above):
        bad = np.flatnonzero(below | above)
        raise AssertionError(
            f"{where}: obs outside the Box at {bad.tolist()}: "
            f"{obs[bad].tolist()} not in "
            f"[{space.low[bad].tolist()}, {space.high[bad].tolist()}]"
        )


def validate_step(obs, reward, terminated, truncated, info, env, where: str) -> None:
    """Check one ``step()`` return tuple."""
    validate_obs(obs, env, where)
    require(isinstance(reward, (float, int, np.floating, np.integer)), f"{where}: reward is {type(reward).__name__}")
    require(math.isfinite(float(reward)), f"{where}: non-finite reward {reward!r}")
    require(
        isinstance(terminated, (bool, np.bool_)),
        f"{where}: terminated is {type(terminated).__name__}, expected bool",
    )
    require(
        isinstance(truncated, (bool, np.bool_)),
        f"{where}: truncated is {type(truncated).__name__}, expected bool",
    )
    require(isinstance(info, dict), f"{where}: info is {type(info).__name__}, expected dict")


REQUIRED_INFO_KEYS = (
    "lap",
    "lap_time",
    "last_lap_time",
    "best_lap_time",
    "lap_times",
    "progress",
    "total_progress_m",
    "speed",
    "lateral_offset",
    "off_track",
    "next_checkpoint",
    "checkpoints_hit",
    "out_lap",
    "telemetry",
    "params",
    "track_name",
    "action",
)

# What info_level="lean" (the training workers) must still carry: everything
# except the four renderer-only keys.
LEAN_INFO_KEYS = tuple(
    k for k in REQUIRED_INFO_KEYS if k not in ("lap_times", "telemetry", "params", "action")
)


def random_rollout(
    env: CarRacingEnv,
    steps: int,
    rng: np.random.Generator,
    where: str,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Step ``steps`` random actions, resetting whenever the episode ends."""
    obs, info = env.reset(seed=seed)
    validate_obs(obs, env, f"{where}: reset")
    require(isinstance(info, dict), f"{where}: reset info is not a dict")

    episodes = 0
    rewards: List[float] = []
    terminal_reasons: Dict[str, int] = {}
    low = env.action_space.low
    high = env.action_space.high
    for i in range(steps):
        action = rng.uniform(low, high).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        validate_step(obs, reward, terminated, truncated, info, env, f"{where}: step {i}")
        rewards.append(float(reward))
        if terminated or truncated:
            episodes += 1
            reason = str(info.get("terminal_reason", "?"))
            terminal_reasons[reason] = terminal_reasons.get(reason, 0) + 1
            obs, info = env.reset()
            validate_obs(obs, env, f"{where}: reset after step {i}")
    return {
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "min_reward": float(np.min(rewards)) if rewards else 0.0,
        "max_reward": float(np.max(rewards)) if rewards else 0.0,
        "reasons": terminal_reasons,
    }


# --------------------------------------------------------------------------
# the checks
# --------------------------------------------------------------------------


def check_spaces(cfg: Dict[str, Any]) -> str:
    """Build the env and verify the advertised spaces."""
    env = CarRacingEnv(config=cfg)
    try:
        n_lidar = int(get_path(cfg, "env.n_lidar", 11))
        obs_space = env.observation_space
        act_space = env.action_space
        print(f"    observation_space = {obs_space}")
        print(f"    action_space      = {act_space}")
        print(f"    track             = {env.track.summary()}")
        print(f"    car               = {env.car.params.bhp:.0f} bhp, {env.car.params.mass:.0f} kg")
        require(obs_space.shape == (7 + n_lidar,), f"obs shape {obs_space.shape} != {(7 + n_lidar,)}")
        require(obs_space.dtype == np.float32, f"obs dtype {obs_space.dtype} != float32")
        require(act_space.shape == (3,), f"action shape {act_space.shape} != (3,)")
        require(
            np.allclose(act_space.low, [-1.0, 0.0, 0.0]),
            f"action low {act_space.low} != [-1, 0, 0]",
        )
        require(
            np.allclose(act_space.high, [1.0, 1.0, 1.0]),
            f"action high {act_space.high} != [1, 1, 1]",
        )
        obs, info = env.reset(seed=0)
        validate_obs(obs, env, "spaces: reset")
        missing = [k for k in REQUIRED_INFO_KEYS if k not in info]
        require(not missing, f"reset info is missing contract keys: {missing}")
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        validate_step(obs, reward, terminated, truncated, info, env, "spaces: step")
        missing = [k for k in REQUIRED_INFO_KEYS if k not in info]
        require(not missing, f"step info is missing contract keys: {missing}")
        require(isinstance(info["out_lap"], (bool, np.bool_)), "info['out_lap'] is not a bool")
    finally:
        env.close()

    import copy as _copy

    # The lean dict feeds the training workers and the racing/* metrics.
    lean = CarRacingEnv(config=cfg, info_level="lean")
    try:
        _, info = lean.reset(seed=0)
        _, _, _, _, step_info = lean.step(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        for where, got in (("reset", info), ("step", step_info)):
            missing = [k for k in LEAN_INFO_KEYS if k not in got]
            require(not missing, f"lean {where} info is missing contract keys: {missing}")
    finally:
        lean.close()

    # A spawn on the start/finish line is timed from t = 0: no out-lap.
    line_cfg = _copy.deepcopy(cfg)
    set_path(line_cfg, "env.random_start", False)
    on_line = CarRacingEnv(config=line_cfg)
    try:
        _, info = on_line.reset(seed=0)
        require(not bool(info["out_lap"]), "a spawn on the start line reported out_lap=True")
    finally:
        on_line.close()
    return (
        f"obs {obs_space.shape}, action {act_space.shape}, info has all "
        f"{len(REQUIRED_INFO_KEYS)} keys (lean {len(LEAN_INFO_KEYS)})"
    )


def check_env_checker(cfg: Dict[str, Any]) -> str:
    """Run the gymnasium and stable-baselines3 environment checkers."""
    notes: List[str] = []

    from gymnasium.utils.env_checker import check_env as gym_check_env

    env = CarRacingEnv(config=cfg)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gym_check_env(env, skip_render_check=True)
        for w in caught:
            print(f"    gymnasium warning: {w.message}")
        notes.append(f"gymnasium check_env OK ({len(caught)} warnings)")
    finally:
        env.close()

    from stable_baselines3.common.env_checker import check_env as sb3_check_env

    env = CarRacingEnv(config=cfg)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sb3_check_env(env, warn=True, skip_render_check=True)
        for w in caught:
            print(f"    sb3 warning: {w.message}")
        notes.append(f"sb3 check_env OK ({len(caught)} warnings)")
    finally:
        env.close()
    return "; ".join(notes)


def check_random_steps(cfg: Dict[str, Any], steps: int) -> str:
    """The main fuzz: random actions across resets on the configured track."""
    env = CarRacingEnv(config=cfg)
    try:
        rng = np.random.default_rng(12345)
        stats = random_rollout(env, steps, rng, "random", seed=7)
    finally:
        env.close()
    return (
        f"{steps} steps, {stats['episodes']} episodes, reward "
        f"[{stats['min_reward']:.2f}, {stats['max_reward']:.2f}] "
        f"mean {stats['mean_reward']:.3f}, ends {stats['reasons']}"
    )


def check_all_tracks(cfg: Dict[str, Any], steps_per_track: int) -> str:
    """Exercise every JSON track that ships with the package."""
    names = Track.available()
    require(names, "no tracks found in car_racing/tracks")
    lines = []
    for name in names:
        env = CarRacingEnv(config=cfg, track=name)
        try:
            require(env.track.name is not None, f"{name}: track has no name")
            rng = np.random.default_rng(abs(hash(name)) % (2**32))
            stats = random_rollout(env, steps_per_track, rng, f"track {name}", seed=3)
            print(
                f"    {name:<12} {env.track.total_length:7.1f} m  "
                f"{env.track.n_checkpoints:3d} cp  width {env.track.width:.1f} m  "
                f"min R {env.track.min_radius:6.1f} m  "
                f"{stats['episodes']} episodes"
            )
            lines.append(name)
        finally:
            env.close()
    return f"{len(lines)} tracks OK: {', '.join(lines)}"


def check_domain_randomization(cfg: Dict[str, Any], episodes: int = 6) -> str:
    """Domain randomisation must vary the params per episode and stay finite."""
    import copy as _copy

    dr_cfg = _copy.deepcopy(cfg)
    set_path(dr_cfg, "training.domain_randomization.enabled", True)
    set_path(dr_cfg, "training.domain_randomization.randomize_track", True)
    set_path(dr_cfg, "env.max_episode_steps", 200)

    env = CarRacingEnv(config=dr_cfg)
    try:
        require(env.domain_randomization, "domain_randomization flag did not take")
        rng = np.random.default_rng(99)
        seen: Dict[str, set] = {}
        tracks = set()
        for ep in range(episodes):
            obs, info = env.reset(seed=100 + ep)
            validate_obs(obs, env, f"dr: reset {ep}")
            params = info.get("params")
            require(isinstance(params, dict), "info['params'] missing under domain randomisation")
            for key, value in params.items():
                require(math.isfinite(float(value)), f"dr: non-finite param {key}={value}")
                seen.setdefault(key, set()).add(round(float(value), 6))
            tracks.add(info.get("track_name"))
            for i in range(60):
                action = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                validate_step(obs, reward, terminated, truncated, info, env, f"dr: ep {ep} step {i}")
                if terminated or truncated:
                    break
        varied = sorted(k for k, v in seen.items() if len(v) > 1)
        require(varied, "no parameter varied across episodes with randomisation on")
        print(f"    varied: {', '.join(varied)}")
        print(f"    tracks seen: {sorted(t for t in tracks if t)}")
        return f"{len(varied)} params varied over {episodes} episodes, {len(tracks)} track(s)"
    finally:
        env.close()


def check_determinism(cfg: Dict[str, Any], steps: int = 120) -> str:
    """The same seed and the same actions must give the same trajectory."""
    actions = np.random.default_rng(5).uniform(
        [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0], size=(steps, 3)
    ).astype(np.float32)

    def rollout() -> Tuple[np.ndarray, np.ndarray]:
        env = CarRacingEnv(config=cfg)
        try:
            obs, _ = env.reset(seed=424242)
            obs_log = [obs.copy()]
            rew_log = []
            for action in actions:
                obs, reward, terminated, truncated, _ = env.step(action)
                obs_log.append(obs.copy())
                rew_log.append(float(reward))
                if terminated or truncated:
                    break
            return np.array(obs_log), np.array(rew_log)
        finally:
            env.close()

    obs_a, rew_a = rollout()
    obs_b, rew_b = rollout()
    require(obs_a.shape == obs_b.shape, f"different episode lengths: {obs_a.shape} vs {obs_b.shape}")
    require(np.array_equal(obs_a, obs_b), "same seed gave different observations")
    require(np.array_equal(rew_a, rew_b), "same seed gave different rewards")
    return f"{len(rew_a)} steps identical across two seeded runs"


def check_vec_env(cfg: Dict[str, Any], n_envs: int = 2, steps: int = 60) -> str:
    """``make_env`` must work as a SubprocVecEnv-style thunk (tested with Dummy)."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([make_env(config=cfg, rank=i, seed=11) for i in range(n_envs)])
    try:
        obs = venv.reset()
        require(obs.shape[0] == n_envs, f"vec obs batch {obs.shape[0]} != {n_envs}")
        require(np.all(np.isfinite(obs)), "non-finite obs from the vec env")
        for i in range(steps):
            actions = np.stack([venv.action_space.sample() for _ in range(n_envs)])
            obs, rewards, dones, infos = venv.step(actions)
            require(np.all(np.isfinite(obs)), f"vec step {i}: non-finite obs")
            require(np.all(np.isfinite(rewards)), f"vec step {i}: non-finite reward")
            require(len(infos) == n_envs, f"vec step {i}: {len(infos)} infos for {n_envs} envs")
        return f"{n_envs} envs x {steps} steps through DummyVecEnv"
    finally:
        venv.close()


def check_throughput(cfg: Dict[str, Any], steps: int = 3000, n_envs: int = 4) -> str:
    """Report single-env and vectorised stepping rates."""
    env = CarRacingEnv(config=cfg, info_level="lean")
    try:
        env.reset(seed=1)
        action = np.array([0.15, 0.8, 0.0], dtype=np.float32)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
        single = steps / max(time.perf_counter() - t0, 1e-9)
    finally:
        env.close()

    from stable_baselines3.common.vec_env import DummyVecEnv

    venv = DummyVecEnv([make_env(config=cfg, rank=i, seed=2, info_level="lean") for i in range(n_envs)])
    try:
        venv.reset()
        batch = np.tile(np.array([0.15, 0.8, 0.0], dtype=np.float32), (n_envs, 1))
        iters = max(1, steps // n_envs)
        t0 = time.perf_counter()
        for _ in range(iters):
            venv.step(batch)
        vec = (iters * n_envs) / max(time.perf_counter() - t0, 1e-9)
    finally:
        venv.close()

    print(f"    single env      {single:9.0f} steps/s")
    print(f"    {n_envs}x DummyVecEnv {vec:9.0f} steps/s")
    return f"{single:.0f} steps/s single, {vec:.0f} steps/s x{n_envs}"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the smoke-test knobs."""
    parser = build_arg_parser("smoke-test the car_racing environment")
    group = parser.add_argument_group("smoke test")
    group.add_argument("--steps", type=int, default=2000, metavar="N", help="random steps in the main fuzz")
    group.add_argument(
        "--track-steps", type=int, default=400, metavar="N", help="random steps per shipped track"
    )
    group.add_argument("--quick", action="store_true", help="fewer steps; for a fast sanity pass")
    group.add_argument("--skip-checker", action="store_true", help="skip the gymnasium/SB3 env checkers")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run every check.  Returns 0 when all passed, 1 otherwise."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    steps = 300 if args.quick else int(args.steps)
    track_steps = 100 if args.quick else int(args.track_steps)

    print("=" * 78)
    print("  car_racing environment smoke test")
    print("=" * 78)
    print(f"  python {sys.version.split()[0]}  numpy {np.__version__}")
    print(f"  config  : {getattr(args, 'config', '')}")
    print(f"  track   : {get_path(cfg, 'track.name')}   dt {get_path(cfg, 'sim.dt')}")
    print(f"  car     : {get_path(cfg, 'car.bhp')} bhp, {get_path(cfg, 'car.mass')} kg, "
          f"mu {get_path(cfg, 'car.friction_coefficient')}")

    runner = Runner()
    runner.run("spaces and info contract", lambda: check_spaces(cfg))
    if not args.skip_checker:
        runner.run("gymnasium + sb3 env checker", lambda: check_env_checker(cfg))
    runner.run(f"{steps} random steps, no NaN, obs in Box", lambda: check_random_steps(cfg, steps))
    runner.run("every shipped track", lambda: check_all_tracks(cfg, track_steps))
    runner.run("domain randomisation", lambda: check_domain_randomization(cfg))
    runner.run("seeded determinism", lambda: check_determinism(cfg))
    runner.run("make_env inside a VecEnv", lambda: check_vec_env(cfg))
    runner.run("throughput", lambda: check_throughput(cfg, steps=1000 if args.quick else 3000))

    code = runner.summary()
    if code:
        print("  SMOKE TEST FAILED", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
