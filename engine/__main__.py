"""CLI entry point: `python -m engine <command>`.

One entry point, one program. All subcommands live in review_cli.py.
"""

from __future__ import annotations

import sys

# Windows consoles default to a legacy codepage (cp1252) that cannot encode the
# non-ASCII glyphs Typer/Rich emit in help and box-drawing. Force UTF-8 on the
# std streams so the CLI renders identically across platforms.
for _stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(_stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")

from .review_cli import app

if __name__ == "__main__":
    app()
