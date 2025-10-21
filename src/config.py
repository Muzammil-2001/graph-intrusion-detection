"""
Centralised configuration loading utilities.

This module reads project-wide defaults (``configs/default.yaml``)
and optional model-specific hyperparameters (``configs/model_params.yaml``)

Each loader returns plain dictionaries; callers are expected to handle
missing keys and apply command-line overrides where necessary.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_MODEL_CONFIG_PATH = Path("configs/model_params.yaml")


def _read_yaml(path: Optional[Path]) -> Dict[str, Any]:
    """Read a YAML file into a dictionary, returning an empty dict if missing."""
    if path is None:
        return {}
    resolved = Path(path)
    if not resolved.exists():
        return {}
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError()
    return data


def load_project_config(config_path: Optional[Path] = None,
    model_config_path: Optional[Path] = None,) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load the project defaults and model-specific parameters."""
    config = _read_yaml(config_path or DEFAULT_CONFIG_PATH)
    model_config = _read_yaml(model_config_path or DEFAULT_MODEL_CONFIG_PATH)
    return config, model_config


def get_nested(config: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    """Retrieve a nested configuration value using a sequence of keys."""
    current: Any = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current
