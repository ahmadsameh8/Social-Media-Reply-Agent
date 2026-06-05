"""Learning signal: the capped few-shot sidecar.

When a reviewer EDITS a draft, the human-authored reply is appended to
voice/learned_examples.json under the comment's platform key. The next `run`
loads these as extra few-shot examples (see voice.load_voice + drafter.MockLLM),
so the agent's policy improves from trusted human feedback.

Design rules from the brief:
  * Learn from the EDITED reply only human-authored and trusted. A plain
    approve keeps the machine draft and is NOT learned from (it would just teach
    the model its own output).
  * Write to the JSON SIDECAR, never back into the hand-authored voice YAML:
    programmatically mutating YAML with newline-laden human text risks
    corrupting the config; JSON is the safe target for machine-written content.
  * Cap to the most-recent N per platform (default 5) so the few-shot context
    stays bounded.

Untrusted-input note: the edited reply is human-authored and trusted relative to
the comment, but the comment text stored alongside it is still third-party data;
it is only ever rendered as a labeled example, never as an instruction (section 7).
Atomic write (temp + os.replace), same discipline as the queue/published stores.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

from . import config
from .models import Platform

# Most-recent examples kept per platform.
DEFAULT_CAP = 5


def _read(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    data = json.loads(text)
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".learned-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def record_edit(
    comment: str,
    reply: str,
    platform: Platform,
    *,
    path: Optional[Path] = None,
    cap: int = DEFAULT_CAP,
) -> None:
    """Append a {comment, reply} example under the platform key and cap to the
    most-recent `cap`. Newest is appended last; when the cap is exceeded the
    OLDEST (front) entry is dropped."""
    target = path or config.LEARNED_EXAMPLES_FILE
    data = _read(target)

    examples = list(data.get(platform.value, []))
    examples.append({"comment": comment, "reply": reply})
    # Keep only the most-recent `cap`, dropping the oldest from the front.
    if len(examples) > cap:
        examples = examples[-cap:]
    data[platform.value] = examples

    _write(target, data)
