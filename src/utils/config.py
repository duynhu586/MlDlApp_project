"""Configuration and path helpers for Hydra-driven pipeline stages."""

from __future__ import annotations

import sys
from pathlib import Path
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "conf"


def ensure_project_root_on_path() -> None:
    """Ensure the repository root is importable when running scripts directly."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def resolve_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the repository root if it is not absolute."""
    path = Path(path_like)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def save_resolved_config(cfg: DictConfig, destination: str | Path) -> Path:
    """Persist the fully resolved OmegaConf configuration as YAML."""
    out_path = resolve_path(destination)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=str(out_path), resolve=True)
    return out_path
