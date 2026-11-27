"""Stop hook: once per session, if code changed but the knowledge base did not, ask Claude to
record what was learned before finishing.

"Changed" means uncommitted changes, or commits made since the session started (the start
commit is saved by session_context.py). Blocks at most once per session, and never when Claude
is already continuing because of a Stop hook, so it cannot loop.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".claude" / "state"
CODE = ("orchardscout/", "scripts/", "tests/")
GENERATED = {"graph.json", "CODEMAP.md", "INDEX.md", "graph.html"}


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=20)
    return r.stdout if r.returncode == 0 else ""


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    if event.get("stop_hook_active"):
        return 0
    sid = re.sub(r"[^\w-]", "", str(event.get("session_id", "")))[:64]
    if not sid:
        return 0
    flag = STATE / f"kb-asked-{sid}.txt"
    if flag.exists():
        return 0
    changed = {ln[3:].strip().strip('"').replace("\\", "/")
               for ln in git("status", "--porcelain").splitlines() if ln.strip()}
    start = STATE / f"start-{sid}.txt"
    if start.exists():
        base = start.read_text(encoding="utf-8").strip()
        changed |= set(git("diff", "--name-only", f"{base}..HEAD").split())
    code = sorted(p for p in changed if p.startswith(CODE))
    notes = [p for p in changed
             if p.startswith("docs/knowledge/") and Path(p).name not in GENERATED]
    if not code or notes:
        return 0
    STATE.mkdir(parents=True, exist_ok=True)
    flag.write_text("asked", encoding="utf-8")
    sys.stderr.write(
        "Before finishing: code changed this session (" + ", ".join(code[:6])
        + (" …" if len(code) > 6 else "") + ") but docs/knowledge was not updated. If the work "
        "produced a result, a decision, a new or fixed failure mode, or changed the plan, record "
        "it with the kb-update skill (and update STATUS.md). If nothing is worth recording, say so "
        "in one line and finish.\n")
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)
