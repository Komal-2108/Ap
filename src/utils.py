"""Shared utilities, config loading, logging, and path resolution."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML project configuration."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT without hardcoded machine paths."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_directories(cfg: dict[str, Any] | None = None) -> None:
    """Create standard output and data directories if missing."""
    dirs = [
        "data/raw",
        "data/processed",
        "models",
        "outputs/charts",
        "outputs/tables",
        "outputs/reports",
        "docs",
    ]
    if cfg and "paths" in cfg:
        for key, val in cfg["paths"].items():
            p = resolve_path(val)
            if key.endswith("_dir"):
                dirs.append(str(p))
            else:
                dirs.append(str(p.parent))
    for d in set(dirs):
        resolve_path(d).mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted module logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
