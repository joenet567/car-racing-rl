"""Configuration loading, CLI overrides and hot-reload for car_racing.

The single source of truth is ``car_racing/config.yaml``.  Everything else in
the project takes a plain nested ``dict`` that came out of here.

Typical use in a script::

    from car_racing.config import build_arg_parser, config_from_args

    parser = build_arg_parser("train a racing agent")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    cfg = config_from_args(args)

``build_arg_parser`` auto-generates a flag for every leaf in config.yaml, so
``--bhp 600 --drag_coefficient 0.30`` works with no extra plumbing, as does the
fully qualified ``--car.bhp 600``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "config.yaml"
TRACKS_DIR = PACKAGE_DIR / "tracks"

BHP_TO_WATT = 745.699872
G = 9.80665


# --------------------------------------------------------------------------
# Loading / merging
# --------------------------------------------------------------------------


def load_yaml(path: os.PathLike | str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Read a YAML file into a plain dict."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not contain a YAML mapping")
    return data


def deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``patch`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def iter_leaves(cfg: Dict[str, Any], prefix: str = "") -> Iterable[Tuple[str, Any]]:
    """Yield ``(dotted_path, value)`` for every non-dict leaf in ``cfg``."""
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from iter_leaves(value, path)
        else:
            yield path, value


def get_path(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Fetch ``cfg['a']['b']`` given ``"a.b"``."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """Assign ``cfg['a']['b'] = value`` given ``"a.b"``, creating dicts as needed."""
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def _leaf_index(cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """Map each leaf *name* to the dotted paths that end with it."""
    index: Dict[str, List[str]] = {}
    for dotted, _ in iter_leaves(cfg):
        index.setdefault(dotted.split(".")[-1], []).append(dotted)
    return index


def preferred_path(matches: List[str]) -> Optional[str]:
    """Pick the winning dotted path for a leaf name, or None if truly ambiguous.

    The shallowest path wins, so ``--bhp`` means ``car.bhp`` rather than
    ``training.domain_randomization.params.bhp``.  A tie at the same depth is
    genuinely ambiguous and must be disambiguated with the full dotted path.
    """
    if not matches:
        return None
    ranked = sorted(matches, key=lambda p: (p.count("."), p))
    if len(ranked) > 1 and ranked[0].count(".") == ranked[1].count("."):
        return None
    return ranked[0]


def resolve_key(cfg: Dict[str, Any], key: str) -> str:
    """Turn a user-supplied key into a dotted path.

    Accepts a full dotted path, or a bare leaf name when it resolves uniquely
    under the shallowest-wins rule of :func:`preferred_path`.
    """
    if get_path(cfg, key, _MISSING) is not _MISSING:
        return key
    matches = _leaf_index(cfg).get(key, [])
    winner = preferred_path(matches)
    if winner is not None:
        return winner
    if matches:
        raise KeyError(
            f"'{key}' is ambiguous; it matches {matches}. Use the full dotted path."
        )
    raise KeyError(f"'{key}' is not a key in the configuration")


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


# --------------------------------------------------------------------------
# Value coercion
# --------------------------------------------------------------------------


def coerce_like(raw: Any, template: Any) -> Any:
    """Coerce a string from the command line to the type of the default value."""
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if isinstance(template, bool):
        low = text.lower()
        if low in ("1", "true", "yes", "y", "on"):
            return True
        if low in ("0", "false", "no", "n", "off"):
            return False
        raise ValueError(f"cannot read {raw!r} as a boolean")
    if isinstance(template, list):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = [p for p in text.replace(",", " ").split() if p]
        if not isinstance(parsed, list):
            parsed = [parsed]
        if template and not isinstance(template[0], str):
            proto = template[0]
            return [coerce_like(str(p), proto) for p in parsed]
        return parsed
    if isinstance(template, int) and not isinstance(template, bool):
        # allow "1e6" / "3.0" for integer fields
        return int(float(text))
    if isinstance(template, float):
        return float(text)
    if template is None:
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError:
            return text
    return text


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def load_config(
    path: os.PathLike | str | None = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load config.yaml (or ``path``) and apply ``overrides``.

    ``overrides`` keys may be dotted paths or unambiguous leaf names; values may
    be strings (they are coerced to the default's type) or already-typed.
    """
    cfg = load_yaml(path or DEFAULT_CONFIG_PATH)
    if overrides:
        apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply ``{key: value}`` overrides to ``cfg`` in place, coercing types."""
    for key, value in overrides.items():
        if value is None:
            continue
        dotted = resolve_key(cfg, key)
        current = get_path(cfg, dotted)
        set_path(cfg, dotted, coerce_like(value, current))
    return cfg


def parse_overrides(pairs: Iterable[str]) -> Dict[str, str]:
    """Turn ``["bhp=600", "car.mass=900"]`` into a dict."""
    out: Dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def build_arg_parser(
    description: str = "",
    config_path: os.PathLike | str = DEFAULT_CONFIG_PATH,
) -> argparse.ArgumentParser:
    """An ArgumentParser carrying one flag per config leaf.

    Adds ``--config PATH`` and ``--set key=value`` (repeatable), plus
    ``--<leaf>`` for every unambiguous leaf name and ``--<dotted.path>`` for
    every leaf.  All config flags default to ``None`` so that "not given" is
    distinguishable from "given the default".
    """
    defaults = load_yaml(config_path)
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=str(config_path),
        help="path to a YAML config file",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        dest="set_overrides",
        help="override any config key, repeatable (e.g. --set car.bhp=600)",
    )

    index = _leaf_index(defaults)
    group = parser.add_argument_group("config overrides (from config.yaml)")
    seen: set[str] = set()
    for dotted, value in iter_leaves(defaults):
        leaf = dotted.split(".")[-1]
        flags = [f"--{dotted}"]
        if preferred_path(index.get(leaf, [])) == dotted and leaf not in seen:
            flags.insert(0, f"--{leaf}")
            seen.add(leaf)
        group.add_argument(
            *flags,
            dest=f"cfg__{dotted}",
            default=None,
            metavar=type(value).__name__.upper() if value is not None else "VALUE",
            help=f"default: {value!r}",
        )
    return parser


def config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """Build the final config dict from parsed args (file + --set + flags)."""
    cfg = load_yaml(getattr(args, "config", None) or DEFAULT_CONFIG_PATH)
    overrides: Dict[str, Any] = {}
    overrides.update(parse_overrides(getattr(args, "set_overrides", []) or []))
    for name, value in vars(args).items():
        if name.startswith("cfg__") and value is not None:
            overrides[name[len("cfg__") :]] = value
    apply_overrides(cfg, overrides)
    return cfg


def describe_overrides(cfg: Dict[str, Any], base: Dict[str, Any]) -> List[str]:
    """Human-readable list of the leaves where ``cfg`` differs from ``base``."""
    out = []
    for dotted, value in iter_leaves(cfg):
        old = get_path(base, dotted, _MISSING)
        if old is not _MISSING and old != value:
            out.append(f"{dotted}: {old!r} -> {value!r}")
    return out


# --------------------------------------------------------------------------
# Hot reload
# --------------------------------------------------------------------------


class ConfigWatcher:
    """Reload a YAML config when the file changes on disk.

    Used by the renderer so physics parameters can be edited live::

        watcher = ConfigWatcher(path, overrides=cli_overrides)
        ...
        if watcher.poll():          # True when the file changed
            car.set_params(CarParams.from_config(watcher.config))
    """

    def __init__(
        self,
        path: os.PathLike | str = DEFAULT_CONFIG_PATH,
        overrides: Optional[Dict[str, Any]] = None,
        min_interval: float = 0.5,
    ) -> None:
        self.path = Path(path)
        self.overrides = dict(overrides or {})
        self.min_interval = float(min_interval)
        self._mtime = self._stat()
        self._last_check = 0.0
        self.config = load_config(self.path, self.overrides)

    def _stat(self) -> float:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return 0.0

    def poll(self, now: Optional[float] = None) -> bool:
        """Return True (and refresh ``self.config``) if the file changed."""
        import time

        now = time.monotonic() if now is None else now
        if now - self._last_check < self.min_interval:
            return False
        self._last_check = now
        mtime = self._stat()
        if mtime and mtime != self._mtime:
            self._mtime = mtime
            try:
                self.config = load_config(self.path, self.overrides)
            except Exception:  # keep the last good config on a bad edit
                return False
            return True
        return False


__all__ = [
    "BHP_TO_WATT",
    "G",
    "DEFAULT_CONFIG_PATH",
    "PACKAGE_DIR",
    "REPO_DIR",
    "TRACKS_DIR",
    "ConfigWatcher",
    "apply_overrides",
    "build_arg_parser",
    "config_from_args",
    "deep_merge",
    "describe_overrides",
    "get_path",
    "iter_leaves",
    "load_config",
    "load_yaml",
    "parse_overrides",
    "resolve_key",
    "set_path",
]
