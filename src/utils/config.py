"""YAML configuration loading with overrides and attribute access."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"


class Config(dict):
    """A dict that also allows attribute access (``cfg.train.epochs``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"Config has no key '{key}'") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        """Return a plain nested ``dict`` copy (e.g. for logging or saving)."""
        return _to_plain(self)


def _wrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return Config({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _to_plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_dotted_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply ``"section.key=value"`` overrides; values are parsed as YAML scalars."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must look like 'a.b=value', got '{item}'")
        dotted_key, raw_value = item.split("=", 1)
        keys = dotted_key.strip().split(".")
        node = cfg
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                raise KeyError(f"Unknown config section '{key}' in override '{item}'")
            node = node[key]
        if keys[-1] not in node:
            raise KeyError(f"Unknown config key '{dotted_key}'")
        node[keys[-1]] = yaml.safe_load(raw_value)
    return cfg


def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
    override_path: str | Path | None = None,
    overrides: Iterable[str] = (),
) -> Config:
    """Load the base YAML config, optionally merging an override file and dotted overrides.

    Args:
        path: Base YAML file (defaults to ``configs/default.yaml``).
        override_path: Optional YAML whose values replace those in the base file.
        overrides: Dotted ``key=value`` strings, e.g. ``["train.epochs=3"]``.

    Returns:
        A :class:`Config` with attribute access.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if override_path is not None:
        with open(override_path, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    cfg = apply_dotted_overrides(cfg, overrides)
    return _wrap(cfg)


def resolve_path(relative: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
