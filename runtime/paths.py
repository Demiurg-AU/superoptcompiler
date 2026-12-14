"""Single resolver for user data locations (PORT-02).

Replaces hard-coded /home/<user>/... defaults. Resolution order:
  1. explicit argument
  2. environment: SUPEROPT_EXPERIENCE_STORE / SUPEROPT_DATA_DIR / SUPEROPT_MIRROR
  3. legacy layout under the *current* HOME, if it already exists
     (~/SUPEROPT_SAVED_WORK/LATEST, ~/SUPEROPT_CLOUD_MIRROR) - keeps existing data in use
  4. XDG: $XDG_DATA_HOME/superopt or ~/.local/share/superopt
Nothing here creates directories; callers that write already create parents.
"""
from __future__ import annotations

import os
from pathlib import Path

STORE_NAME = "self_learning_experience.jsonl"


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home())


def data_dir() -> Path:
    env = os.environ.get("SUPEROPT_DATA_DIR")
    if env:
        return Path(env).expanduser()
    legacy = _home() / "SUPEROPT_SAVED_WORK" / "LATEST"
    if legacy.is_dir():
        return legacy
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else _home() / ".local" / "share") / "superopt"


def experience_store(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get("SUPEROPT_EXPERIENCE_STORE")
    if env:
        return Path(env).expanduser()
    return data_dir() / STORE_NAME


def mirror_root(explicit: str | os.PathLike | None = None) -> str:
    """Mirror target; may be an rclone remote (e.g. 'remote:bucket'), so kept as str."""
    if explicit:
        return str(explicit)
    env = os.environ.get("SUPEROPT_MIRROR")
    if env:
        return env
    legacy = _home() / "SUPEROPT_CLOUD_MIRROR"
    if legacy.is_dir():
        return str(legacy)
    return str(data_dir() / "cloud_mirror")
