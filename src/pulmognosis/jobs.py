"""Long-running commands for a notebook: start in the background with a log, look at progress, run again safely.

A job is one shell command. `start` writes its output to `<logs>/<name>.log` and its process id to
`<logs>/<name>.pid`; closing the browser does not stop it. `status` says whether it is still running and shows
the end of the log; `start` refuses to launch a second copy of a job that is still running.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def python_command(*args: str) -> str:
    """`python arg arg ...` for the interpreter running this code, quoted for this platform's shell."""
    parts = (sys.executable, *args)
    return subprocess.list2cmdline(parts) if sys.platform == "win32" else " ".join(shlex.quote(a) for a in parts)


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A finished child that nobody waited for stays a zombie and still answers kill(0): ask the kernel for its state.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def is_running(name: str, logs: str | Path) -> bool:
    pid_file = Path(logs) / f"{name}.pid"
    if not pid_file.exists():
        return False
    try:
        return _pid_alive(int(pid_file.read_text().strip()))
    except ValueError:
        return False


def start(name: str, command: str, logs: str | Path, cwd: str | Path | None = None, env: dict | None = None) -> bool:
    """Start `command` in the background. Returns False (and starts nothing) if `name` is already running."""
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    if is_running(name, logs):
        return False
    log = open(logs / f"{name}.log", "w", encoding="utf-8", buffering=1)
    log.write(f"$ {command}\n")
    log.flush()
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    process = subprocess.Popen(command, shell=True, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}, **kwargs)
    (logs / f"{name}.pid").write_text(str(process.pid))
    return True


def tail(path: str | Path, lines: int = 8) -> str:
    path = Path(path)
    if not path.exists():
        return "(no log yet)"
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return "\n".join(text.rstrip().splitlines()[-lines:])


def status(name: str, logs: str | Path, lines: int = 8, grep: str | None = None) -> str:
    """'running' or 'not running', then the end of the log (only lines containing `grep`, if given)."""
    logs = Path(logs)
    head = f"{name}: {'RUNNING' if is_running(name, logs) else 'not running'}"
    path = logs / f"{name}.log"
    if grep and path.exists():
        text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        shown = [ln for ln in text.splitlines() if grep in ln and not ln.startswith("$ ")][-lines:]  # "$ ..." is the echoed command
        return head + "\n" + "\n".join(shown or ["(nothing matching yet)"]) + "\n--- last line: " + tail(path, 1)
    return head + "\n" + tail(path, lines)


def run(command: str, cwd: str | Path | None = None, tail_lines: int = 0) -> int:
    """Run `command` in the foreground, showing its output as it comes (or only the last `tail_lines` lines)."""
    process = subprocess.Popen(command, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"})
    kept: list[str] = []
    for line in process.stdout:
        if tail_lines:
            kept = (kept + [line])[-tail_lines:]
        else:
            print(line, end="", flush=True)
    code = process.wait()
    if tail_lines:
        print("".join(kept), end="")
    if code:
        print(f"\n[exit code {code}]")
    return code
