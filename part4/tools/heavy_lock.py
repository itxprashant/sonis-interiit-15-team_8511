"""Run a command while holding the machine-wide heavy-compute lock, so model-inference jobs run one at a time.

This laptop has 8 logical cores and ~16 GB RAM with little of it free, so two jobs that each load a speech
model (MMS, w2v-BERT, CAM++/ResNet, UTMOS ...) at the same time page and slow each other down badly.
Every job that loads a model or extracts features goes through this wrapper; cheap numpy/sklearn work on
cached features does not need it.

    <python> <repo>/tools/heavy_lock.py <label> -- <command> [args ...]

- Waits (checking every 20 s) until logs/heavy.lock can be created exclusively, then runs the command with
  the caller's working directory, streams its output, and removes the lock when the command exits
  (also on error or Ctrl-C).
- Keeps Windows awake while the command runs (same call as naturalness/keepawake.py).
- A lock older than 75 minutes is taken over only if the process that holds it has exited (every job is capped
  at 1 hour). If the holder is still running past the cap, waiters keep waiting and say so, so two heavy jobs
  never run side by side.
- `<python> tools/heavy_lock.py --status` prints who holds the lock.
- `<label> --poll 2 -- <command>` checks every 2 s instead, so a short job (a few minutes) takes the next free slot
  ahead of long waiting jobs. Use it only for short jobs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "logs" / "heavy.lock"
STALE_S = 75 * 60
POLL_S = 20


def read_lock() -> dict:
    try:
        return json.loads(LOCK.read_text(encoding="utf-8"))
    except Exception:
        return {}


def pid_alive(pid: int) -> bool:
    """True if process `pid` is still running. (On Windows os.kill(pid, 0) would terminate it, so not that.)"""
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # access denied: it exists
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _unlink() -> None:
    """Remove the lock file; on Windows a waiter reading it at that moment makes unlink fail briefly, so retry."""
    for _ in range(100):
        try:
            LOCK.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.1)


def acquire(label: str, poll_s: float = POLL_S) -> None:
    waited, t0, last_print = 0.0, time.time(), -1e9
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            info = read_lock()
            age = time.time() - float(info.get("start", time.time()))
            if age > STALE_S:
                pid = info.get("pid")
                if pid is not None and pid_alive(int(pid)):
                    # over the cap but still running: never start a second heavy job beside it
                    if time.time() - last_print >= 300:
                        last_print = time.time()
                        print(f"[heavy_lock] {label}: '{info.get('label', '?')}' is over the cap ({age / 60:.0f} min) "
                              f"but still running (pid {pid}); waiting", flush=True)
                    time.sleep(poll_s)
                    waited = time.time() - t0
                    continue
                print(f"[heavy_lock] {label}: taking over stale lock {info} (holder has exited)", flush=True)
                _unlink()
                continue
            if time.time() - last_print >= 300:
                last_print = time.time()
                print(f"[heavy_lock] {label}: waiting for '{info.get('label', '?')}' ({age / 60:.0f} min in)", flush=True)
            time.sleep(poll_s)
            waited = time.time() - t0
            continue
        except PermissionError:  # the file is being removed by its holder or a taker-over right now
            time.sleep(poll_s)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"label": label, "pid": os.getpid(), "start": time.time(), "cwd": os.getcwd()}, fh)
        print(f"[heavy_lock] {label}: acquired after {waited / 60:.1f} min", flush=True)
        return


def release() -> None:
    if read_lock().get("pid") == os.getpid():
        _unlink()


def keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main(argv: list[str]) -> int:
    if argv[:1] == ["--status"]:
        info = read_lock()
        print("free" if not info else f"held by '{info.get('label')}' for {(time.time() - info['start']) / 60:.0f} min ({info.get('cwd')})")
        return 0
    poll_s = POLL_S
    if len(argv) > 3 and argv[1] == "--poll":  # <label> --poll S -- cmd: a short job that should win the next free slot
        poll_s = float(argv[2])
        argv = [argv[0]] + argv[3:]
    if "--" not in argv or argv.index("--") != 1 or len(argv) < 3:
        print(__doc__)
        return 2
    label, cmd = argv[0], argv[2:]
    exe = Path(cmd[0])
    if exe.exists():  # Windows CreateProcess does not resolve relative paths with forward slashes
        cmd[0] = str(exe.resolve())
    else:
        import shutil

        cmd[0] = shutil.which(cmd[0]) or cmd[0]
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    acquire(label, poll_s)
    keep_awake()
    started = time.time()
    try:
        code = subprocess.call(cmd)
    finally:
        release()
    print(f"[heavy_lock] {label}: released after {(time.time() - started) / 60:.1f} min, exit {code}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
