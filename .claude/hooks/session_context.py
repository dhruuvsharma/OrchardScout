"""SessionStart hook: print a compact snapshot of the project (Claude Code adds it to context).

Runs at startup, resume, /clear and after compaction. Standard library only. Never fails the
session: any error is reported in one line and the hook exits 0.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".claude" / "state"


def sh(args: list[str], timeout: float = 10) -> str:
    try:
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def ago(t: float) -> str:
    s = time.time() - t
    if s < 3600:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h" if s < 86400 else f"{s / 86400:.0f} d"


def main() -> None:
    try:
        event = json.load(sys.stdin)
    except (ValueError, OSError):
        event = {}
    source = event.get("source", "startup")
    out = [f"# Session snapshot ({source}; from .claude/hooks/session_context.py)"]

    branch = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    head = sh(["git", "rev-parse", "HEAD"])
    counts = sh(["git", "rev-list", "--left-right", "--count", "@{u}...HEAD"]).split()
    sync = f" (behind {counts[0]}, ahead {counts[1]} of upstream)" if len(counts) == 2 else ""
    out.append(f"- Git: branch `{branch}` at {head[:7]}{sync}")
    log = sh(["git", "log", "-5", "--format=%h %ad %s", "--date=short"])
    if log:
        out += ["- Recent commits:"] + [f"  - {ln}" for ln in log.splitlines()]
    status = [ln for ln in sh(["git", "status", "--porcelain"]).splitlines() if ln.strip()]
    if status:
        shown = ", ".join(ln[3:] for ln in status[:12])
        more = " …" if len(status) > 12 else ""
        out.append(f"- Uncommitted: {len(status)} paths: {shown}{more}")
    else:
        out.append("- Working tree clean")

    gpu = sh(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
              "--format=csv,noheader"])
    if gpu:
        apps = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                   "--format=csv,noheader"])
        # On Windows the list also holds desktop apps with memory "[N/A]"; keep real CUDA jobs.
        jobs = [ln for ln in apps.splitlines() if ln.strip() and "N/A" not in ln]
        busy = f"; running: {'; '.join(jobs[:4])}" if jobs else "; no CUDA jobs running"
        out.append(f"- GPU: {gpu}{busy}")

    runs = ROOT / "runs"
    if runs.is_dir():
        dirs = [p for p in runs.iterdir() if p.is_dir()]
        recent = sorted(dirs, key=lambda p: -p.stat().st_mtime)[:5]
        if recent:
            out.append("- Latest run folders: " + ", ".join(
                f"runs/{p.name} ({ago(p.stat().st_mtime)} ago)" for p in recent))

    exp = ROOT / "docs" / "knowledge" / "experiments.md"
    if exp.exists():
        heads = re.findall(r"^## (.+)$", exp.read_text(encoding="utf-8"), flags=re.M)
        if heads:
            out.append("- Last logged experiments: " + "; ".join(heads[-3:]))

    kb = ROOT / "tools" / "kb.py"
    if kb.exists():
        line = sh([sys.executable, str(kb), "build", "--quiet"], timeout=30)
        if line:
            out.append("- " + line.replace("\n", "\n  "))

    out.append("- Orientation: docs/knowledge/STATUS.md (in CLAUDE.md), CODEMAP.md, "
               "`python tools/kb.py show <id>` / `search <words>`.")

    sid = re.sub(r"[^\w-]", "", str(event.get("session_id", "")))[:64]
    if sid and head:
        STATE.mkdir(parents=True, exist_ok=True)
        f = STATE / f"start-{sid}.txt"
        if not f.exists():
            f.write_text(head, encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never block a session start
        print(f"(session snapshot unavailable: {type(e).__name__}: {e})")
    sys.exit(0)
