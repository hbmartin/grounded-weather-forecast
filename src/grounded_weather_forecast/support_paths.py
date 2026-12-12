"""Lazy support/staging paths shared by readers and scheduled wrapper startup."""

import os
from pathlib import Path


def application_support_dir() -> Path:
    if "HOME" in os.environ and not os.environ["HOME"].strip():
        raise ValueError("HOME is empty; specify the published station path explicitly")
    home = Path.home()
    if not home.is_absolute():
        raise ValueError("home directory must be absolute")
    return home / "Library/Application Support/grounded-weather-forecast"


def published_station_path() -> Path:
    return runtime_state_dir() / "staged/current.json"


def runtime_state_dir() -> Path:
    configured = os.environ.get("GWF_RUNTIME_ROOT")
    if configured is None:
        return application_support_dir()
    path = Path(configured)
    if not path.is_absolute():
        raise ValueError("GWF_RUNTIME_ROOT must be an absolute path")
    return path / "publish"
