"""Config + path resolution.

Centralizes every on-disk location and the YAML/JSON loaders so the rest of the
engine never hardcodes a path. Paths are resolved relative to the project root
(the parent of this `engine/` package) so `python -m engine ...` works from any
working directory.

Voice specs and safety_rules.yaml are loaded here but only *consumed* from
Phase 2/3 onward; in the Phase 1 spine the safety gate is a pass-through stub
and the drafter emits a fixed line, so a missing rules file is tolerated.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Project root = parent of the engine/ package directory.
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
VOICE_DIR = ROOT / "voice"

COMMENTS_FILE = DATA_DIR / "comments.json"
QUEUE_FILE = DATA_DIR / "queue.json"
PUBLISHED_FILE = DATA_DIR / "published.json"

SAFETY_RULES_FILE = ROOT / "safety_rules.yaml"
LEARNED_EXAMPLES_FILE = VOICE_DIR / "learned_examples.json"

ENV_FILE = ROOT / ".env"


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no python-dotenv dependency).

    Reads KEY=VALUE lines from the project-root .env and sets any that aren't
    already in the environment.

    The path is resolved at CALL time (default: module-level ENV_FILE) so tests
    can redirect it by monkeypatching config.ENV_FILE.
    """
    path = path if path is not None else ENV_FILE
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        # Strip surrounding quotes if present.
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dict. Raises FileNotFoundError if absent."""
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_safety_rules() -> dict[str, Any]:
    """Load safety_rules.yaml. Returns {} if the file does not exist yet
    (the Phase 1 spine uses a pass-through gate and does not require it)."""
    if not SAFETY_RULES_FILE.exists():
        return {}
    return load_yaml(SAFETY_RULES_FILE)
