"""Train a PPO agent to drive the circuit.

    python -m car_racing.training.train --bhp 600 --drag_coefficient 0.30 \
        --total_timesteps 2000000

Every leaf of ``config.yaml`` is already a command-line flag (see
:mod:`car_racing.config`), so the physics can be changed without touching a
file.  This module adds only the flags that are *not* config leaves:
``--resume``, ``--eval/--no-eval``, ``--dry-run``, ``--track``,
``--domain-randomization/--fixed-params`` and ``--monitor-csv``.

Structure:

* ``n_envs`` workers in a ``SubprocVecEnv`` (``DummyVecEnv`` when ``n_envs == 1``).
  Windows spawns rather than forks, so *everything* that creates processes sits
  behind ``if __name__ == "__main__":`` and the env factories are the picklable
  thunks returned by :func:`car_racing.env.make_env`.
* ``VecNormalize`` (obs + reward) when ``training.normalize``; the statistics are
  saved beside every checkpoint, every new best model and the final model,
  because a policy trained on normalised observations is useless without them.
* With domain randomisation on, a ``car.*`` value given on the command line is
  *pinned*: it is dropped from the randomised set, so ``--bhp 800`` means 800.
* TensorBoard gets SB3's usual scalars plus a ``racing/*`` group
  (:class:`RacingMetricsCallback`) pulled straight out of the env ``info`` dicts.

Artifacts, all under ``training.save_dir`` / ``training.tensorboard_log``:

    <run_name>_final.zip                      final policy
    <run_name>_vecnormalize.pkl               its observation statistics
    <run_name>_best/best_model.zip            best policy by mean eval reward
    <run_name>_best/vecnormalize.pkl          the statistics that best model was evaluated with
    <run_name>_<N>_steps.zip                  periodic checkpoints
    <run_name>_vecnormalize_<N>_steps.pkl     their statistics

``--resume PATH`` continues a run: the config's PPO hyperparameters (and gamma
of the reward normaliser) replace the saved ones, and ``--total_timesteps`` is
the *target total*, so ``--resume ..._final.zip --total_timesteps 5e6`` trains
whatever is missing to reach five million.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from car_racing.config import (
    REPO_DIR,
    build_arg_parser,
    config_from_args,
    describe_overrides,
    get_path,
    load_yaml,
    parse_overrides,
    resolve_key,
    set_path,
)
from car_racing.env import make_env

# --------------------------------------------------------------------------
# paths / small helpers
# --------------------------------------------------------------------------

_MISSING = object()


def resolve_path(value: Any, base: Path = REPO_DIR) -> Path:
    """Turn a config path (usually repo-relative) into an absolute ``Path``."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (base / path)


# "<run>_<N>_steps", the name SB3's CheckpointCallback gives a checkpoint.
_CHECKPOINT_STEM = re.compile(r"(?P<prefix>.+)_(?P<steps>\d+)_steps")


def find_vecnormalize(model_path: Path) -> Optional[Path]:
    """Locate the ``VecNormalize`` statistics that belong to ``model_path``.

    A policy trained on normalised observations is meaningless without its own
    statistics - and quietly wrong with somebody else's - so only the exact
    pairings this project writes are accepted:

    ``<run>_final.zip``              -> ``<run>_vecnormalize.pkl``
    ``<run>_<N>_steps.zip``          -> ``<run>_vecnormalize_<N>_steps.pkl``
    ``<run>_best/best_model.zip``    -> ``<run>_best/vecnormalize.pkl``
    ``<name>.zip``                   -> ``<name>_vecnormalize.pkl``

    There is deliberately no "the only pkl in the folder" guess: a model from a
    run trained with ``normalize: false`` would inherit a neighbouring run's
    statistics and be fed garbage observations.  ``None`` means "raw obs".
    """
    model_path = Path(model_path)
    stem = model_path.stem
    parent = model_path.parent
    candidates = [parent / f"{stem}_vecnormalize.pkl"]
    if stem == "best_model":
        # EvalCallback's fixed name; train.py drops the stats beside it on
        # every new best (SaveVecNormalizeCallback).
        candidates.append(parent / "vecnormalize.pkl")
    if stem.endswith("_final"):
        candidates.append(parent / f"{stem[: -len('_final')]}_vecnormalize.pkl")
    match = _CHECKPOINT_STEM.fullmatch(stem)
    if match:
        candidates.append(
            parent / f"{match['prefix']}_vecnormalize_{match['steps']}_steps.pkl"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def saved_num_timesteps(model_path: Path) -> Optional[int]:
    """``num_timesteps`` stored in an SB3 ``.zip``, read without loading the model.

    SB3 keeps its scalar attributes as JSON in the archive member ``data``;
    peeking at it lets ``--resume`` print its plan (and bail out when there is
    nothing left to train) before spawning a single worker process.
    """
    try:
        with zipfile.ZipFile(str(model_path)) as archive:
            data = json.loads(archive.read("data").decode("utf-8"))
        return int(data.get("num_timesteps", 0))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def explicit_cli_keys(args: argparse.Namespace, cfg: Dict[str, Any]) -> Set[str]:
    """Dotted config paths the user set explicitly on the command line.

    Covers ``--<leaf> V``, ``--<dotted.path> V`` and ``--set key=V``, whether or
    not ``V`` happens to equal the file's value - "given" is what matters when
    deciding whether to honour a setting over a script's own default.
    """
    keys: Set[str] = set()
    for name, value in vars(args).items():
        if name.startswith("cfg__") and value is not None:
            keys.add(name[len("cfg__") :])
    for key in parse_overrides(getattr(args, "set_overrides", []) or []):
        try:
            keys.add(resolve_key(cfg, key))
        except KeyError:  # config_from_args already rejected it; be tolerant
            keys.add(key)
    return keys


def pin_cli_physics(
    cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    explicit: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Any]]:
    """Stop domain randomisation from overwriting physics the user asked for.

    Every reset draws each ``training.domain_randomization.params`` entry
    uniformly from its range, which would silently replace a ``--bhp 800``
    given on the command line.  A ``car.*`` leaf that differs from the config
    *file* (or was named explicitly in ``explicit``) is therefore removed from
    the randomised set in ``cfg`` - in place, so it must run before the envs
    are built.

    Returns ``(randomised {name: (lo, hi)}, pinned {name: value})``.
    """
    explicit = explicit or set()
    params = get_path(cfg, "training.domain_randomization.params", None)
    if not isinstance(params, dict):
        return {}, {}
    pinned: Dict[str, Any] = {}
    for name in list(params):
        dotted = f"car.{name}"
        value = get_path(cfg, dotted, _MISSING)
        if value is _MISSING:
            continue
        if dotted in explicit or value != get_path(base_cfg, dotted, _MISSING):
            pinned[name] = value
            del params[name]
    randomised: Dict[str, Tuple[float, float]] = {}
    for name, rng in params.items():
        try:
            randomised[name] = (float(rng[0]), float(rng[-1]))
        except (TypeError, IndexError, ValueError):
            pass  # the env warns about malformed ranges itself
    return randomised, pinned


def resolve_device(requested: str) -> Tuple[str, str]:
    """Resolve ``auto`` to a concrete torch device.

    Returns ``(device, note)``.  PPO with an ``MlpPolicy`` this small is usually
    *faster on the CPU* - the GPU round-trip costs more than the 256x256 forward
    pass saves - so the note says so rather than silently picking either.
    """
    import torch

    want = str(requested or "auto").lower()
    cuda_ok = torch.cuda.is_available()
    if want == "auto":
        device = "cuda" if cuda_ok else "cpu"
    elif want.startswith("cuda") and not cuda_ok:
        device, want = "cpu", "cuda (unavailable)"
    else:
        device = want

    note = ""
    if device.startswith("cuda"):
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover - driver hiccup
            name = "cuda device"
        note = f"{name}; note: a small MlpPolicy often trains faster with --device cpu"
    else:
        note = f"{torch.get_num_threads()} torch threads"
    return device, note


def _int(cfg: Dict[str, Any], dotted: str, default: int) -> int:
    value = get_path(cfg, dotted, default)
    return int(default if value is None else value)


def _float(cfg: Dict[str, Any], dotted: str, default: float) -> float:
    value = get_path(cfg, dotted, default)
    return float(default if value is None else value)


def _bool(cfg: Dict[str, Any], dotted: str, default: bool) -> bool:
    value = get_path(cfg, dotted, default)
    return bool(default if value is None else value)


# --------------------------------------------------------------------------
# vectorised environments
# --------------------------------------------------------------------------


def build_vec_env(
    cfg: Dict[str, Any],
    n_envs: int,
    seed: int,
    track: Optional[str] = None,
    info_level: str = "lean",
    monitor_dir: Optional[Path] = None,
    force_dummy: bool = False,
    start_index: int = 0,
):
    """Build the (un-normalised) vectorised environment.

    ``info_level="lean"`` drops the four renderer-only ``info`` keys, which
    roughly halves what ``SubprocVecEnv`` pushes through its pipes every step.
    The ``racing/*`` metrics only read keys that survive.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    n_envs = max(1, int(n_envs))
    fns = [
        make_env(
            config=cfg,
            track=track,
            rank=start_index + i,
            seed=int(seed),
            monitor_path=str(monitor_dir) if monitor_dir else None,
            info_level=info_level,
        )
        for i in range(n_envs)
    ]
    if n_envs == 1 or force_dummy:
        return DummyVecEnv(fns)
    # Windows has no fork; "spawn" is the only start method that works and it
    # requires the caller to be under a __main__ guard (see main()).
    return SubprocVecEnv(fns, start_method="spawn")


def wrap_normalize(venv, cfg: Dict[str, Any], training: bool = True, norm_reward: Optional[bool] = None):
    """Wrap ``venv`` in ``VecNormalize`` when ``training.normalize`` is set."""
    if not _bool(cfg, "training.normalize", True):
        return venv
    from stable_baselines3.common.vec_env import VecNormalize

    return VecNormalize(
        venv,
        training=training,
        norm_obs=True,
        norm_reward=training if norm_reward is None else bool(norm_reward),
        clip_obs=10.0,
        gamma=_float(cfg, "training.gamma", 0.99),
    )


# --------------------------------------------------------------------------
# callbacks
# --------------------------------------------------------------------------

try:  # pragma: no cover - SB3 is a hard dependency in practice
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:  # pragma: no cover
    BaseCallback = object  # type: ignore[assignment,misc]


class RacingMetricsCallback(BaseCallback):  # type: ignore[valid-type,misc]
    """Log the racing-specific scalars TensorBoard cannot infer from reward.

    Everything comes from the env ``info`` dicts, which SB3 hands the callback
    in ``self.locals["infos"]``.  Values are recorded in ``_on_rollout_end`` so
    they land in the same ``logger.dump()`` PPO does after each rollout - that
    is what guarantees the tags exist in the event file from the first rollout
    on, instead of appearing only once some episode happens to finish.

    Tags (all ``racing/``):

    ``lap_time_best``   best valid lap in the rolling window, seconds
    ``lap_time_last``   most recently completed lap, seconds
    ``laps_completed``  mean valid laps per finished episode
    ``progress``        mean centreline metres covered per finished episode
    ``off_track_rate``  fraction of finished episodes that ended off track
    ``mean_speed``      mean speed over the rollout, m/s

    A lap time of ``0`` means "no valid lap completed yet" - early in training
    that is the normal state and a sentinel reads better on a graph than a gap.
    """

    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window = max(1, int(window))
        self._reset_state()

    def _reset_state(self) -> None:
        w = getattr(self, "window", 100)
        self._lap_times: deque = deque(maxlen=w * 4)
        self._ep_laps: deque = deque(maxlen=w)
        self._ep_progress: deque = deque(maxlen=w)
        self._ep_off_track: deque = deque(maxlen=w)
        self._ep_stuck: deque = deque(maxlen=w)
        self._ep_steps: deque = deque(maxlen=w)
        self._last_lap_time = 0.0
        self._last_progress_m = 0.0
        self._speed_sum = 0.0
        self._speed_n = 0
        self._off_track_steps = 0
        self._steps = 0
        self._episodes = 0

    def _on_training_start(self) -> None:
        self._reset_state()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or ()
        for info in infos:
            if not isinstance(info, dict):
                continue
            self._steps += 1

            speed = info.get("speed")
            if speed is not None:
                self._speed_sum += float(speed)
                self._speed_n += 1
            if info.get("off_track"):
                self._off_track_steps += 1

            progress_m = info.get("total_progress_m")
            if progress_m is not None:
                self._last_progress_m = float(progress_m)

            # A lap was credited on this step: record its time.
            if info.get("laps_this_step"):
                lap_time = info.get("last_lap_time")
                if lap_time:
                    self._lap_times.append(float(lap_time))
                    self._last_lap_time = float(lap_time)

            # "episode_laps" is only present on the terminal/truncating step.
            if "episode_laps" in info:
                self._episodes += 1
                self._ep_laps.append(float(info.get("episode_laps", 0) or 0.0))
                self._ep_progress.append(
                    float(
                        info.get(
                            "episode_progress_m",
                            info.get("total_progress_m", 0.0) or 0.0,
                        )
                    )
                )
                reason = str(info.get("terminal_reason", ""))
                self._ep_off_track.append(1.0 if reason == "off_track" else 0.0)
                self._ep_stuck.append(1.0 if reason == "stuck" else 0.0)
                episode = info.get("episode")
                if isinstance(episode, dict) and "l" in episode:
                    self._ep_steps.append(float(episode["l"]))
        return True

    def _on_rollout_end(self) -> None:
        self._dump()

    # -- reporting ---------------------------------------------------------
    @staticmethod
    def _mean(values: Sequence[float], default: float = 0.0) -> float:
        return float(np.mean(values)) if len(values) else float(default)

    def _dump(self) -> None:
        record = self.logger.record
        record("racing/lap_time_best", min(self._lap_times) if self._lap_times else 0.0)
        record("racing/lap_time_last", self._last_lap_time)
        record("racing/laps_completed", self._mean(self._ep_laps))
        record(
            "racing/progress",
            self._mean(self._ep_progress, self._last_progress_m),
        )
        step_off_rate = self._off_track_steps / self._steps if self._steps else 0.0
        record(
            "racing/off_track_rate",
            self._mean(self._ep_off_track, step_off_rate),
        )
        record(
            "racing/mean_speed",
            self._speed_sum / self._speed_n if self._speed_n else 0.0,
        )
        # extras - not part of the contract, cheap and useful
        record("racing/lap_time_mean", self._mean(self._lap_times))
        record("racing/laps_total", float(len(self._lap_times)))
        record("racing/stuck_rate", self._mean(self._ep_stuck))
        record("racing/episodes", float(self._episodes))
        if self._ep_steps:  # only present when the envs are Monitor-wrapped
            record("racing/episode_length", self._mean(self._ep_steps))

        self._speed_sum = 0.0
        self._speed_n = 0
        self._off_track_steps = 0
        self._steps = 0


class SaveVecNormalizeCallback(BaseCallback):  # type: ignore[valid-type,misc]
    """Dump ``VecNormalize`` statistics next to a model (used on each new best).

    A saved policy without its observation statistics cannot be replayed, and
    ``EvalCallback`` only writes the ``.zip``.  As ``callback_on_new_best`` it
    fires right after ``best_model.zip`` is written and before training
    resumes, so the statistics saved are exactly the ones the evaluation was
    run with (``EvalCallback`` syncs them into the eval env first).

    With normalisation off there is nothing to save - but a ``vecnormalize.pkl``
    left in the folder by an earlier, normalised run of the same name would now
    be paired with the new ``best_model.zip`` by :func:`find_vecnormalize`, so
    it is removed.
    """

    def __init__(self, save_path: Path, name: str = "vecnormalize.pkl", verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = Path(save_path)
        self.name = name

    def _on_step(self) -> bool:
        target = self.save_path / self.name
        venv = self.model.get_vec_normalize_env()
        if venv is not None:
            self.save_path.mkdir(parents=True, exist_ok=True)
            venv.save(str(target))
            if self.verbose:
                print(f"  saved {target}")
        elif target.is_file():
            target.unlink()
            if self.verbose:
                print(f"  removed stale {target} (this run is not normalised)")
        return True


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


def build_model(
    cfg: Dict[str, Any],
    venv,
    device: str,
    tensorboard_log: Optional[Path],
    resume: Optional[Path] = None,
    verbose: int = 1,
):
    """Create (or reload) the PPO model described by ``cfg["training"]``."""
    from stable_baselines3 import PPO

    n_steps = _int(cfg, "training.n_steps", 2048)
    n_envs = int(getattr(venv, "num_envs", 1))
    batch_size = _int(cfg, "training.batch_size", 64)
    buffer = n_steps * n_envs
    if batch_size > buffer:
        print(
            f"[warn] batch_size {batch_size} exceeds the rollout buffer "
            f"({n_steps} x {n_envs} = {buffer}); clamping to {buffer}"
        )
        batch_size = buffer
    if buffer % batch_size:
        print(
            f"[warn] rollout buffer {buffer} is not a multiple of batch_size "
            f"{batch_size}; the last minibatch of each epoch will be short"
        )

    net_arch = get_path(cfg, "training.net_arch", [256, 256]) or [256, 256]
    policy_kwargs = {"net_arch": [int(n) for n in net_arch]}
    tb = str(tensorboard_log) if tensorboard_log else None

    # The optimisation hyperparameters, as the config (and CLI) state them.
    hyper: Dict[str, Any] = {
        "learning_rate": _float(cfg, "training.learning_rate", 3e-4),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": _int(cfg, "training.n_epochs", 10),
        "gamma": _float(cfg, "training.gamma", 0.99),
        "gae_lambda": _float(cfg, "training.gae_lambda", 0.95),
        "clip_range": _float(cfg, "training.clip_range", 0.2),
        "ent_coef": _float(cfg, "training.ent_coef", 0.0),
        "vf_coef": _float(cfg, "training.vf_coef", 0.5),
        "max_grad_norm": _float(cfg, "training.max_grad_norm", 0.5),
    }

    if resume is not None:
        print(f"resuming from {resume}")
        # custom_objects replaces the pickled values before PPO._setup_model()
        # runs, and _setup_model() rebuilds everything derived from them: the
        # lr and clip-range schedules and the rollout buffer (sized n_steps x
        # n_envs, discounting with gamma / gae_lambda).  So a resumed run
        # trains with the hyperparameters the banner shows, not the ones frozen
        # into the zip.  The network shape and gSDE cannot change - the saved
        # weights define them - so those are only checked.
        model = PPO.load(
            str(resume),
            env=venv,
            device=device,
            tensorboard_log=tb,
            custom_objects=dict(hyper),
        )
        saved_arch = (getattr(model, "policy_kwargs", {}) or {}).get("net_arch")
        if saved_arch is not None and list(saved_arch) != policy_kwargs["net_arch"]:
            print(
                f"[warn] training.net_arch {policy_kwargs['net_arch']} ignored: the "
                f"saved policy is {saved_arch} and its weights fix that shape"
            )
        if bool(model.use_sde) != _bool(cfg, "training.use_sde", False):
            print(f"[warn] training.use_sde ignored: the saved policy has use_sde={model.use_sde}")
        return model

    model = PPO(
        str(get_path(cfg, "training.policy", "MlpPolicy") or "MlpPolicy"),
        venv,
        use_sde=_bool(cfg, "training.use_sde", False),
        seed=_int(cfg, "training.seed", 0),
        device=device,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tb,
        verbose=verbose,
        **hyper,
    )
    bias_toward_driving(model)
    return model


# Initial mean of [steer, throttle, brake] for a new policy (see below).
INITIAL_ACTION_BIAS = {1: 0.5, 2: -0.5}


def bias_toward_driving(model) -> None:
    """Start a new policy off pressing the throttle rather than the brake.

    SB3 initialises the action head with tiny weights and a zero bias, so the
    untrained policy samples N(0, 1) per pedal, clipped to [0, 1]: throttle
    and brake are each ~0.32 on average.  The brakes are rated 22 m/s^2 and
    the engine is capped at 10 m/s^2, so equal pedal pressure decelerates the
    car at ~4 m/s^2 - the rolling start bleeds away within a second or two and
    almost every early episode ends "stuck" having seen no racing at all
    (measured: 24/30 episodes, ~21 m of progress each).  Biasing the mean to
    throttle +0.5 / brake -0.5 makes the expected pedal input net-positive
    (~0.50 throttle vs ~0.17 brake) while leaving the full action range
    reachable - learning can still pull either mean anywhere it likes.
    """
    import torch

    with torch.no_grad():
        bias = model.policy.action_net.bias
        for index, value in INITIAL_ACTION_BIAS.items():
            bias[index] = float(value)


def model_hyperparameters(model) -> Dict[str, Any]:
    """The hyperparameters a (possibly resumed) model will actually train with."""
    buf = getattr(model, "rollout_buffer", None)
    return {
        "learning_rate": float(model.lr_schedule(1.0)),
        "n_steps": int(model.n_steps),
        "buffer": f"{getattr(buf, 'buffer_size', '?')} x {getattr(buf, 'n_envs', '?')}",
        "batch_size": int(model.batch_size),
        "n_epochs": int(model.n_epochs),
        "gamma": float(model.gamma),
        "buffer_gamma": float(getattr(buf, "gamma", float("nan"))),
        "gae_lambda": float(model.gae_lambda),
        "clip_range": float(model.clip_range(1.0)),
        "ent_coef": float(model.ent_coef),
        "vf_coef": float(model.vf_coef),
        "max_grad_norm": float(model.max_grad_norm),
    }


# --------------------------------------------------------------------------
# banner
# --------------------------------------------------------------------------

_BANNER_CAR_KEYS = (
    "mass",
    "bhp",
    "max_acceleration",
    "drag_coefficient",
    "lift_coefficient",
    "friction_coefficient",
    "frontal_area",
    "wheelbase",
    "max_steer_angle_deg",
    "max_brake_decel",
)


def print_banner(
    cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    device: str,
    device_note: str,
    n_envs: int,
    vec_kind: str,
    paths: Dict[str, Path],
    dry_run: bool = False,
    randomised: Optional[Dict[str, Tuple[float, float]]] = None,
    pinned: Optional[Dict[str, Any]] = None,
    resume_plan: Optional[str] = None,
) -> None:
    """Print the physics in effect, the overrides applied and where output goes.

    ``randomised``/``pinned`` come from :func:`pin_cli_physics`; ``resume_plan``
    is the "resuming at N steps, training M more to reach T" line.
    """
    line = "=" * 78
    print(line)
    print(f"  car_racing - PPO training{'  [DRY RUN]' if dry_run else ''}")
    print(line)

    car = cfg.get("car", {}) or {}
    print("  physics in effect")
    for key in _BANNER_CAR_KEYS:
        if key in car:
            print(f"    {key:<24} {car[key]}")
    power_w = float(car.get("bhp", 0.0)) * 745.699872
    mass = float(car.get("mass", 1.0)) or 1.0
    print(f"    {'power / mass':<24} {power_w / mass:.1f} W/kg")

    sim = cfg.get("sim", {}) or {}
    print(
        f"  sim                        dt={sim.get('dt')} substeps={sim.get('substeps')} "
        f"integrator={sim.get('integrator')}"
    )
    print(
        f"  track                      {get_path(cfg, 'track.name')} "
        f"(resample {get_path(cfg, 'track.resample_spacing')} m)"
    )
    dr_on = _bool(cfg, "training.domain_randomization.enabled", False)
    print(
        f"  domain randomisation       {'ON' if dr_on else 'off'}"
        + (
            f"  (randomize_track={_bool(cfg, 'training.domain_randomization.randomize_track', False)})"
            if dr_on
            else ""
        )
    )
    if dr_on:
        # The "physics in effect" block above shows base values; these are the
        # ones every reset overwrites, and the ones the CLI held still.
        rand_txt = "  ".join(f"{k} [{lo:g}, {hi:g}]" for k, (lo, hi) in (randomised or {}).items())
        print(f"    randomised:              {rand_txt or '(nothing)'}")
        if pinned:
            pin_txt = "  ".join(f"{k}={v}" for k, v in pinned.items())
            print(f"    pinned by CLI:           {pin_txt}")
    print(
        f"  ppo                        n_steps={get_path(cfg, 'training.n_steps')} "
        f"batch={get_path(cfg, 'training.batch_size')} "
        f"epochs={get_path(cfg, 'training.n_epochs')} "
        f"lr={get_path(cfg, 'training.learning_rate')} "
        f"clip={get_path(cfg, 'training.clip_range')}"
    )
    print(
        f"                             gamma={get_path(cfg, 'training.gamma')} "
        f"gae_lambda={get_path(cfg, 'training.gae_lambda')} "
        f"ent_coef={get_path(cfg, 'training.ent_coef')} "
        f"vf_coef={get_path(cfg, 'training.vf_coef')} "
        f"max_grad_norm={get_path(cfg, 'training.max_grad_norm')}"
    )
    print(f"  envs                       {n_envs} x {vec_kind}")
    print(f"  device                     {device}  ({device_note})")
    print(f"  total_timesteps            {get_path(cfg, 'training.total_timesteps')}"
          + ("  (target total)" if resume_plan else ""))
    if resume_plan:
        print(f"  resume                     {resume_plan}")
    for label, path in paths.items():
        print(f"  {label:<26} {path}")

    diffs = describe_overrides(cfg, base_cfg)
    if diffs:
        print("  overrides")
        for item in diffs:
            print(f"    {item}")
    else:
        print("  overrides                  (none - config.yaml as written)")
    print(line)
    sys.stdout.flush()


# --------------------------------------------------------------------------
# dry run
# --------------------------------------------------------------------------


def run_dry(model, venv, n_transitions: int = 2000) -> Dict[str, Any]:
    """Step the built stack without learning, to prove the plumbing works.

    Returns a small summary dict; the effective ``CarParams`` are read back out
    of ``info["params"]`` so a ``--bhp 800`` on the command line can be seen to
    have reached the physics inside the worker process.
    """
    n_envs = int(getattr(venv, "num_envs", 1))
    iters = max(1, math.ceil(n_transitions / n_envs))
    obs = venv.reset()
    t0 = time.perf_counter()
    rewards: List[float] = []
    speeds: List[float] = []
    episodes = 0
    params: Dict[str, Any] = {}
    reasons: Dict[str, int] = {}
    for _ in range(iters):
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, dones, infos = venv.step(action)
        rewards.append(float(np.mean(reward)))
        for info in infos:
            if not isinstance(info, dict):
                continue
            if not params and isinstance(info.get("params"), dict):
                params = dict(info["params"])
            if info.get("speed") is not None:
                speeds.append(float(info["speed"]))
            if "episode_laps" in info:
                episodes += 1
                reason = str(info.get("terminal_reason", "?"))
                reasons[reason] = reasons.get(reason, 0) + 1
        if np.any(dones):
            pass  # VecEnv auto-resets; nothing to do
    elapsed = time.perf_counter() - t0
    steps = iters * n_envs
    return {
        "vec_steps": iters,
        "transitions": steps,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed if elapsed > 0 else float("inf"),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "episodes": episodes,
        "terminal_reasons": reasons,
        "params": params,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """``build_arg_parser`` plus the flags that are not config leaves."""
    parser = build_arg_parser("train a PPO agent to race the circuit")
    group = parser.add_argument_group("training script")
    group.add_argument(
        "--track",
        default=None,
        metavar="NAME",
        help="track to train on (shorthand for --track.name)",
    )
    group.add_argument(
        "--resume",
        default=None,
        metavar="PATH",
        help="continue training from an existing .zip: its matching VecNormalize "
        "statistics are loaded, the config's PPO hyperparameters replace the saved "
        "ones, and --total_timesteps is the TARGET TOTAL (trains only what is missing)",
    )
    group.add_argument(
        "--eval",
        dest="eval_enabled",
        action="store_true",
        default=None,
        help="run periodic evaluation and keep the best model (default: on when eval_freq > 0)",
    )
    group.add_argument(
        "--no-eval",
        dest="eval_enabled",
        action="store_false",
        help="skip the evaluation env entirely",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="build the whole stack, step it --dry-run-steps times, print a "
        "summary and exit without learning or saving",
    )
    group.add_argument(
        "--dry-run-steps",
        type=int,
        default=2000,
        metavar="N",
        help="transitions to step during --dry-run",
    )
    group.add_argument(
        "--domain-randomization",
        dest="domain_randomization",
        action="store_true",
        default=None,
        help="force training.domain_randomization.enabled = true",
    )
    group.add_argument(
        "--fixed-params",
        dest="domain_randomization",
        action="store_false",
        help="force training.domain_randomization.enabled = false",
    )
    group.add_argument(
        "--monitor-csv",
        action="store_true",
        help="write per-worker Monitor CSV files under <save_dir>/<run_name>_monitor",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point.  Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = config_from_args(args)
    base_cfg = load_yaml(getattr(args, "config", None))

    if args.track:
        set_path(cfg, "track.name", str(args.track))
    if args.domain_randomization is not None:
        set_path(cfg, "training.domain_randomization.enabled", bool(args.domain_randomization))

    # Physics given on the command line must survive domain randomisation;
    # this edits cfg, so it has to happen before any env is built from it.
    randomised: Dict[str, Tuple[float, float]] = {}
    pinned: Dict[str, Any] = {}
    if _bool(cfg, "training.domain_randomization.enabled", False):
        randomised, pinned = pin_cli_physics(cfg, base_cfg, explicit_cli_keys(args, cfg))

    run_name = str(get_path(cfg, "training.run_name", "ppo_racer") or "ppo_racer")
    seed = _int(cfg, "training.seed", 0)
    n_envs = max(1, _int(cfg, "training.n_envs", 1))
    total_timesteps = max(1, _int(cfg, "training.total_timesteps", 100_000))

    # --resume: --total_timesteps is the target total, so work out what is left
    # *before* spawning workers - there may be nothing to do at all.
    resume_path: Optional[Path] = None
    resume_plan: Optional[str] = None
    if args.resume:
        resume_path = Path(args.resume).expanduser()
        if not resume_path.is_file():
            print(f"[error] --resume {resume_path} does not exist", file=sys.stderr)
            return 2
        already = saved_num_timesteps(resume_path)
        if already is None:
            print(f"[error] --resume {resume_path} is not a stable-baselines3 model zip", file=sys.stderr)
            return 2
        remaining = total_timesteps - already
        if remaining <= 0:
            print(
                f"nothing to train: {resume_path.name} is already at {already} steps and "
                f"--total_timesteps {total_timesteps} is the target TOTAL on --resume, not "
                f"extra steps. Pass --total_timesteps above {already} to continue."
            )
            return 0
        resume_plan = f"resuming at {already} steps, training {remaining} more to reach {total_timesteps}"

    save_dir = resolve_path(get_path(cfg, "training.save_dir", "car_racing/training/models"))
    tb_dir = resolve_path(get_path(cfg, "training.tensorboard_log", "car_racing/training/tb"))
    if not args.dry_run:  # a dry run leaves no trace on disk, not even folders
        save_dir.mkdir(parents=True, exist_ok=True)
        tb_dir.mkdir(parents=True, exist_ok=True)

    final_path = save_dir / f"{run_name}_final.zip"
    vecnorm_path = save_dir / f"{run_name}_vecnormalize.pkl"
    best_dir = save_dir / f"{run_name}_best"
    monitor_dir = (save_dir / f"{run_name}_monitor") if args.monitor_csv else None

    device, device_note = resolve_device(str(get_path(cfg, "training.device", "auto")))

    from stable_baselines3.common.utils import set_random_seed

    set_random_seed(seed, using_cuda=device.startswith("cuda"))

    vec_kind = "DummyVecEnv" if n_envs == 1 else "SubprocVecEnv(spawn)"
    print_banner(
        cfg,
        base_cfg,
        device,
        device_note,
        n_envs,
        vec_kind,
        {
            "model ->": final_path,
            "vecnormalize ->": vecnorm_path,
            "best model ->": best_dir,
            "tensorboard ->": tb_dir / run_name,
        },
        dry_run=bool(args.dry_run),
        randomised=randomised,
        pinned=pinned,
        resume_plan=resume_plan,
    )

    # The dry run wants the full info dict so info["params"] can be inspected;
    # real training uses the lean one to keep the subprocess pipes small.
    info_level = "full" if args.dry_run else "lean"
    venv = build_vec_env(
        cfg,
        n_envs=n_envs,
        seed=seed,
        info_level=info_level,
        monitor_dir=monitor_dir,
    )
    venv = wrap_normalize(venv, cfg, training=True)

    if resume_path is not None and _bool(cfg, "training.normalize", True):
        sibling = find_vecnormalize(resume_path)
        if sibling is None:
            print(
                "[warn] no matching VecNormalize statistics for "
                f"{resume_path.name}; resuming with FRESH observation "
                "statistics, which will disturb the policy"
            )
        else:
            from stable_baselines3.common.vec_env import VecNormalize

            inner = venv.venv if hasattr(venv, "venv") else venv
            venv = VecNormalize.load(str(sibling), inner)
            venv.training = True
            venv.norm_reward = True
            # The pickle carries the discount of the run that wrote it; the
            # reward scale it tracks is a running std of the gamma-discounted
            # return, so it must discount like the PPO it now feeds.
            venv.gamma = _float(cfg, "training.gamma", 0.99)
            print(f"loaded normalisation statistics from {sibling}")

    model = build_model(cfg, venv, device, tb_dir, resume=resume_path)
    start_timesteps = int(model.num_timesteps) if resume_path is not None else 0
    # What learn() is asked for: SB3 adds num_timesteps itself when
    # reset_num_timesteps=False, so on resume this is the *remaining* count.
    learn_timesteps = max(total_timesteps - start_timesteps, 0)

    # ---------------------------------------------------------------- dry run
    if args.dry_run:
        hp = model_hyperparameters(model)
        vn = model.get_vec_normalize_env()
        print("-" * 78)
        print(
            f"model:   {'resumed at ' + str(start_timesteps) + ' steps' if resume_path else 'new'}"
            f" -> learn() would run {learn_timesteps} steps to reach {total_timesteps}"
        )
        print(
            f"         in effect: lr={hp['learning_rate']:g} n_steps={hp['n_steps']} "
            f"(rollout buffer {hp['buffer']}) batch={hp['batch_size']} epochs={hp['n_epochs']} "
            f"clip={hp['clip_range']:g}"
        )
        print(
            f"                    gamma={hp['gamma']:g} (buffer {hp['buffer_gamma']:g}) "
            f"gae_lambda={hp['gae_lambda']:g} ent_coef={hp['ent_coef']:g} "
            f"vf_coef={hp['vf_coef']:g} max_grad_norm={hp['max_grad_norm']:g}"
        )
        if vn is not None:
            print(f"         VecNormalize gamma={vn.gamma:g}  (obs count {float(vn.obs_rms.count):.0f})")
        bias = model.policy.action_net.bias.detach().cpu().numpy()
        print(f"         action mean bias [steer, throttle, brake] = {np.round(bias, 3).tolist()}")

        summary = run_dry(model, venv, n_transitions=max(1, int(args.dry_run_steps)))
        print(
            f"dry run: {summary['transitions']} transitions "
            f"({summary['vec_steps']} vector steps x {n_envs} envs) in "
            f"{summary['seconds']:.2f} s = {summary['steps_per_second']:.0f} steps/s"
        )
        print(
            f"         mean step reward {summary['mean_reward']:+.3f}   "
            f"mean speed {summary['mean_speed']:.1f} m/s   "
            f"episodes finished {summary['episodes']} {summary['terminal_reasons']}"
        )
        params = summary["params"]
        if params:
            shown = ", ".join(
                f"{k}={params[k]:g}"
                for k in ("bhp", "mass", "drag_coefficient", "friction_coefficient")
                if k in params
            )
            print(f"         env info['params']: {shown}")
            print(f"         env info['params']['bhp'] = {params.get('bhp')}")
        else:
            print("         [warn] no info['params'] seen (info_level too lean?)")
        print("dry run OK - nothing was trained and nothing was saved")
        print("-" * 78)
        venv.close()
        return 0

    # -------------------------------------------------------------- callbacks
    from stable_baselines3.common.callbacks import (
        CallbackList,
        CheckpointCallback,
        EvalCallback,
    )

    callbacks: List[Any] = [RacingMetricsCallback()]

    # Both SB3 callbacks below count *calls*, and a call happens once per
    # vector step = n_envs transitions, while the config counts transitions.
    # Hence the // n_envs: eval_freq 250000 with 8 envs is every 31250 calls.
    checkpoint_freq = _int(cfg, "training.checkpoint_freq", 0)
    if checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=max(checkpoint_freq // n_envs, 1),
                save_path=str(save_dir),
                name_prefix=run_name,
                save_vecnormalize=True,
                verbose=1,
            )
        )

    eval_freq = _int(cfg, "training.eval_freq", 0)
    eval_enabled = (eval_freq > 0) if args.eval_enabled is None else bool(args.eval_enabled)
    eval_venv = None
    if eval_enabled and eval_freq > 0:
        eval_venv = build_vec_env(
            cfg,
            n_envs=1,
            seed=seed + 10_000,
            info_level="full",
            force_dummy=True,
        )
        # training=False freezes the statistics; norm_reward=False keeps the
        # reported eval reward in real reward units.
        eval_venv = wrap_normalize(eval_venv, cfg, training=False, norm_reward=False)
        callbacks.append(
            EvalCallback(
                eval_venv,
                best_model_save_path=str(best_dir),
                log_path=str(best_dir),
                eval_freq=max(eval_freq // n_envs, 1),
                n_eval_episodes=_int(cfg, "training.n_eval_episodes", 5),
                deterministic=True,
                render=False,
                # best_model.zip is useless without the statistics it was
                # evaluated with: save them beside it on every new best.
                callback_on_new_best=SaveVecNormalizeCallback(best_dir, verbose=1),
                verbose=1,
            )
        )
    elif eval_enabled and eval_freq <= 0:
        print("[warn] evaluation requested but training.eval_freq <= 0; skipping")

    # ---------------------------------------------------------------- learn
    t0 = time.perf_counter()
    interrupted = False
    try:
        model.learn(
            total_timesteps=learn_timesteps,
            callback=CallbackList(callbacks),
            tb_log_name=run_name,
            reset_num_timesteps=resume_path is None,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted - saving what we have")
    elapsed = time.perf_counter() - t0

    model.save(str(final_path))
    saved = [final_path]
    vec_env = model.get_vec_normalize_env()
    if vec_env is not None:
        vec_env.save(str(vecnorm_path))
        saved.append(vecnorm_path)
    elif vecnorm_path.is_file():
        # An earlier normalised run of the same name left its statistics here;
        # find_vecnormalize would pair them with this raw-observation model.
        vecnorm_path.unlink()
        print(f"  removed stale {vecnorm_path} (this run is not normalised)")

    venv.close()
    if eval_venv is not None:
        eval_venv.close()

    print("=" * 78)
    session_steps = int(model.num_timesteps) - start_timesteps
    rate = f"{session_steps / elapsed:.0f} steps/s" if elapsed > 0 else "n/a"
    print(
        f"  {'interrupted after' if interrupted else 'finished'} "
        f"{session_steps} steps in {elapsed / 60.0:.2f} min ({rate})"
        + (f"; model now at {model.num_timesteps} steps" if resume_path is not None else "")
    )
    for path in saved:
        print(f"  saved {path}")
    if best_dir.exists():
        print(f"  best model dir {best_dir}")
    print(f"  tensorboard --logdir {tb_dir}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    # Windows spawns child processes by re-importing this module, so every
    # process-creating call has to sit behind this guard.
    raise SystemExit(main())
