"""Brand voice: load voice/<platform>.yaml into a VoiceSpec.

Voice is DATA, not code. The drafter composes replies from a VoiceSpec, and the
safety gate reads max_length / must_not from it. Because voice lives in config,
the learning loop and a live "add a rule" demo are config edits, not
code changes.

`load_voice(platform)` reads the platform YAML and merges in any learned
few-shot examples from voice/learned_examples.json (the sidecar; empty
for now, so this is forward-compatible at zero cost). The hand-authored
YAML is never written back to — machine-written examples go only to the JSON
sidecar.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from . import config
from .models import Platform


class EmojiPolicy(str, Enum):
    none = "none"
    sparing = "sparing"
    freely = "freely"


class Register(str, Enum):
    """Word-choice register the drafter selects on. Kept as an explicit config
    field rather than inferred from the free-text `tone` (inference is brittle
    e.g. the professional tone literally contains the word 'slang' in 'no slang')."""
    formal = "formal"
    casual = "casual"


class FewShot(BaseModel):
    comment: str
    reply: str


class VoiceSpec(BaseModel):
    # `register` is a method on pydantic's BaseModel, so the field is named
    # `voice_register` internally and aliased to `register` in the YAML.
    model_config = ConfigDict(populate_by_name=True)

    platform: Platform
    tone: str
    voice_register: Register = Field(default=Register.formal, alias="register")
    max_length: int
    must: list[str] = []
    must_not: list[str] = []
    few_shot: list[FewShot] = []


def _load_learned(platform: Platform) -> list[FewShot]:
    """Load learned few-shot examples for a platform from the sidecar JSON.
    Returns [] if the file or the platform key is absent."""
    path = config.LEARNED_EXAMPLES_FILE
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8") or "{}")
    return [FewShot(**ex) for ex in data.get(platform.value, [])]


def load_voice(platform: Platform) -> VoiceSpec:
    """Load the VoiceSpec for a platform: the hand-authored YAML plus any learned
    few-shot examples (appended after the authored ones)."""
    raw = config.load_yaml(config.VOICE_DIR / f"{platform.value}.yaml")
    spec = VoiceSpec(**raw)
    spec.few_shot = spec.few_shot + _load_learned(platform)
    return spec
