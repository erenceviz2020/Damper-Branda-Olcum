from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when the project configuration is missing or malformed."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either input."""
    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load, validate, and path-resolve a YAML project configuration."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, Mapping):
        raise ConfigError("The YAML root must be a mapping.")

    config = deepcopy(dict(payload))
    required = (
        "paths",
        "segmentation",
        "geometry",
        "validation",
        "render",
        "inference",
    )
    missing = [key for key in required if not isinstance(config.get(key), Mapping)]
    if missing:
        raise ConfigError(f"Missing config sections: {', '.join(missing)}")

    root = config_path.parent
    config["config_path"] = str(config_path)
    config["project_root"] = str(root)

    path_config = dict(config["paths"])
    for key, value in path_config.items():
        candidate = Path(str(value)).expanduser()
        path_config[key] = str(candidate if candidate.is_absolute() else (root / candidate).resolve())
    config["paths"] = path_config

    model_path = Path(str(config["segmentation"]["model_path"])).expanduser()
    config["segmentation"]["model_path"] = str(
        model_path if model_path.is_absolute() else (root / model_path).resolve()
    )
    return config


def apply_overrides(config: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply programmatic overrides, useful for CLI paths and tests."""
    return deep_merge(config, overrides)

