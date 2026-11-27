"""PostToolUse hook (Edit/Write/MultiEdit): run ruff on an edited Python file.

If ruff reports problems, they go back to Claude (exit code 2) so they get fixed while the
change is fresh. Uses the repo's ruff settings (pyproject.toml). Does nothing for other files
or when ruff is not installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    path = (event.get("tool_input") or {}).get("file_path") or ""
    if not path.endswith(".py"):
        return 0
    p = Path(path)
    try:
        p.resolve().relative_to(ROOT)
    except ValueError:
        return 0
    if not p.exists():
        return 0
    venv_ruff = ROOT / ".venv" / "Scripts" / "ruff.exe"
    ruff = str(venv_ruff) if venv_ruff.exists() else shutil.which("ruff")
    if not ruff:
        return 0
    r = subprocess.run([ruff, "check", "--quiet", "--output-format", "concise", str(p)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=60)
    if r.returncode == 0 or not r.stdout.strip():
        return 0
    lines = r.stdout.strip().splitlines()
    sys.stderr.write(f"ruff found {len(lines)} issue(s) in {p.name}; fix them (or say why not):\n"
                     + "\n".join(lines[:30]) + ("\n…" if len(lines) > 30 else "") + "\n")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # a broken hook must not block editing
        sys.exit(0)
