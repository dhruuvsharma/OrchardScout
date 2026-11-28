"""GPU watchdog: suspend every OrchardScout run while the GPU is too hot.

A second layer on top of the in-process guard (orchardscout/thermal.py), which each run
applies to itself only. This process watches the GPU for all of them: at ``--pause-at``
(default 67 C) it suspends every process whose command line contains ``--match`` (default
``scripts``) and the project folder, and resumes them all once the GPU is at ``--resume-at``
(60 C). Suspended runs lose no work and their results do not change (the simulator steps in
lockstep with the agent).

    .venv\\Scripts\\python tools\\gpu_watchdog.py              # until Ctrl+C or the stop file
    .venv\\Scripts\\python tools\\gpu_watchdog.py --until-idle  # exit when no run is left
    type nul > runs\\gpu_watchdog.stop                         # stop gracefully

Do not kill it while it has runs suspended: they would stay frozen (resume them with
``resume(pid)`` from this module).

Windows: NtSuspendProcess / NtResumeProcess via ctypes; elsewhere SIGSTOP / SIGCONT.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchardscout.thermal import default_reader  # noqa: E402


def find_runs(match: str) -> list[int]:
    """PIDs of python processes started from this project whose command line has ``match``."""
    me = os.getpid()
    if sys.platform == "win32":
        ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                             text=True, timeout=30).stdout.strip()
        if not out:
            return []
        rows = json.loads(out)
        rows = rows if isinstance(rows, list) else [rows]
        procs = [(r["ProcessId"], r.get("CommandLine") or "") for r in rows]
    else:
        procs = []
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode()
                except OSError:
                    continue
                procs.append((int(d.name), cmd))
    return [pid for pid, cmd in procs
            if pid != me and match in cmd and "gpu_watchdog" not in cmd
            and ("scripts" in cmd or str(ROOT) in cmd)]


def _win_call(fn: str, pid: int) -> bool:
    handle = ctypes.windll.kernel32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
    if not handle:
        return False
    try:
        return getattr(ctypes.windll.ntdll, fn)(handle) == 0
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def suspend(pid: int) -> bool:
    if sys.platform == "win32":
        return _win_call("NtSuspendProcess", pid)
    try:
        os.kill(pid, signal.SIGSTOP)
        return True
    except OSError:
        return False


def resume(pid: int) -> bool:
    if sys.platform == "win32":
        return _win_call("NtResumeProcess", pid)
    try:
        os.kill(pid, signal.SIGCONT)
        return True
    except OSError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pause-at", type=float, default=67.0)
    ap.add_argument("--resume-at", type=float, default=60.0)
    ap.add_argument("--match", default="scripts")
    ap.add_argument("--poll", type=float, default=0.25, help="s between temperature reads")
    ap.add_argument("--rescan", type=float, default=20.0, help="s between process scans")
    ap.add_argument("--until-idle", action="store_true", help="exit when no run is left")
    ap.add_argument("--stop-file", default=str(ROOT / "runs" / "gpu_watchdog.stop"),
                    help="create this file to stop gracefully (resumes every run first); "
                         "killing the watchdog while runs are suspended leaves them frozen")
    args = ap.parse_args()
    stop_file = Path(args.stop_file)
    stop_file.unlink(missing_ok=True)
    import threading

    read = default_reader()
    state = {"pids": find_runs(args.match)}
    stop = threading.Event()

    def scan() -> None:  # the process scan takes 1-3 s; never let it stall temperature reads
        while not stop.wait(args.rescan):
            try:
                state["pids"] = find_runs(args.match)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass

    threading.Thread(target=scan, daemon=True).start()
    paused, peak, t_beat = [], 0.0, time.monotonic()
    print(f"watchdog: GPU {read():.0f} C, suspend runs at {args.pause_at:.0f} C, resume at "
          f"{args.resume_at:.0f} C; {len(state['pids'])} processes", flush=True)
    try:
        while True:
            pids = state["pids"]
            if time.monotonic() - t_beat >= 60.0:
                t_beat = time.monotonic()
                print(f"{time.strftime('%H:%M:%S')} GPU {read():.0f} C, peak {peak:.0f} C, "
                      f"{len(pids)} processes", flush=True)
            if stop_file.exists():
                stop_file.unlink(missing_ok=True)
                print(f"watchdog: stop file found; peak {peak:.0f} C", flush=True)
                return  # the finally block resumes anything still suspended
            if args.until_idle and not pids and not paused:
                print(f"watchdog: no runs left; peak {peak:.0f} C", flush=True)
                return
            temp = read()
            peak = max(peak, temp)
            if not paused and temp >= args.pause_at and pids:
                paused = [p for p in pids if suspend(p)]
                print(f"{time.strftime('%H:%M:%S')} GPU {temp:.0f} C: suspended "
                      f"{len(paused)} runs", flush=True)
            elif paused and temp > args.resume_at:
                # a run started during the pause would otherwise heat the GPU unchecked
                # (and keep the others frozen for minutes)
                new = [p for p in pids if p not in paused and suspend(p)]
                if new:
                    paused += new
                    print(f"{time.strftime('%H:%M:%S')} GPU {temp:.0f} C: suspended "
                          f"{len(new)} new runs", flush=True)
            elif paused and temp <= args.resume_at:
                for p in paused:
                    resume(p)
                print(f"{time.strftime('%H:%M:%S')} GPU {temp:.0f} C: resumed "
                      f"{len(paused)} runs", flush=True)
                paused = []
            time.sleep(args.poll)
    finally:
        stop.set()
        for p in paused:  # never leave a run suspended
            resume(p)


if __name__ == "__main__":
    main()
