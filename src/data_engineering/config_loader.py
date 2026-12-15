"""Configuration loader and canonical path resolver for the Data Engineering pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load pipeline YAML configuration and attach resolved absolute paths."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved: dict[str, Path] = {}
    for key, rel_path in cfg["paths"].items():
        resolved[key] = REPO_ROOT / rel_path
    cfg["resolved_paths"] = resolved
    cfg["repo_root"] = REPO_ROOT
    return cfg


def ensure_phase1_dirs(cfg: dict[str, Any]) -> None:
    """Create Phase 1 DE output directories without modifying data/raw/."""
    rp = cfg["resolved_paths"]
    for key in (
        "synthetic_pristine_dir",
        "synthetic_raw_dir",
        "synthetic_quarantine_dir",
        "synthetic_logs_dir",
        "docs_dir",
    ):
        rp[key].mkdir(parents=True, exist_ok=True)
