"""Local Windows service lifecycle helpers for AI StudyMate.

Only an Ollama server process launched by this application is eligible for
idle shutdown. A server that was already running is treated as externally owned.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state"
ACTIVITY_FILE = STATE / "last_activity.txt"
OLLAMA_OWNER_FILE = STATE / "ollama-owned.json"
OPERATIONS_DIR = STATE / "active_operations"
OPERATION_LOCK = STATE / "operation.lock"  # JSON status metadata
OPERATION_GUARD = STATE / "operation.guard"  # OS-level cross-process mutex
_OPERATION_LOCAL = threading.local()
_PROCESS_OPERATION_GUARD = threading.Lock()
OLLAMA_LOG = ROOT / "logs" / "ollama.log"
from .config import IDLE_SECONDS
_OLLAMA_START_LOCK = threading.Lock()


def _ensure_dirs() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)


def touch_activity() -> None:
    """Record meaningful UI/application activity as a Unix timestamp."""
    _ensure_dirs()
    tmp = STATE / f"last_activity-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}.tmp"
    tmp.write_text(str(time.time()), encoding="utf-8")
    os.replace(tmp, ACTIVITY_FILE)


def _ollama_executable() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def ollama_ready(timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def ensure_ollama_running(wait_seconds: int = 40) -> None:
    """Ensure Ollama is available; claim ownership only if we start it."""
    with _OLLAMA_START_LOCK:
        _ensure_dirs()
        if ollama_ready():
            touch_activity()
            return

        executable = _ollama_executable()
        if not executable:
            raise RuntimeError("Ollama was not found. Install Ollama, then run start.bat again.")

        # Remove only stale ownership metadata. Never terminate a process based
        # on a stale PID from a previous run.
        try:
            OLLAMA_OWNER_FILE.unlink(missing_ok=True)
        except OSError:
            pass

        creationflags = 0
        if os.name == "nt":
            creationflags = (getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                             | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                             | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        log_handle = open(OLLAMA_LOG, "ab")
        try:
            proc = subprocess.Popen(
                [executable, "serve"], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                stdout=log_handle, stderr=subprocess.STDOUT,
                creationflags=creationflags,
                start_new_session=(os.name != "nt"),
            )
        finally:
            log_handle.close()

        owner = {
            "pid": proc.pid,
            "executable": str(Path(executable).resolve()),
            "started_epoch": time.time(),
            "started_by": "AI-StudyMate",
        }
        tmp = OLLAMA_OWNER_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(owner), encoding="utf-8")
        os.replace(tmp, OLLAMA_OWNER_FILE)

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("Ollama exited during startup. Check logs/ollama.log.")
            if ollama_ready():
                touch_activity()
                return
            time.sleep(1)
        raise RuntimeError("Ollama did not become ready. Check logs/ollama.log.")


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _try_acquire_operation_guard():
    """Acquire the OS-level operation mutex without waiting; return its handle."""
    _ensure_dirs()
    handle = open(OPERATION_GUARD, "a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except (OSError, BlockingIOError):
        handle.close()
        return None


def _release_operation_guard(handle):
    if handle is None:
        return
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        handle.close()


def _read_operation_metadata():
    try:
        data = json.loads(OPERATION_LOCK.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("operation"):
            return data
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        pass
    return None


def get_active_operation():
    """Return active metadata, using the OS mutex as the source of truth.

    A stale JSON status file cannot block future work: if the guard mutex is
    available, no operation owns it and the stale metadata is discarded.
    """
    _ensure_dirs()
    if _PROCESS_OPERATION_GUARD.locked():
        return _read_operation_metadata() or {"operation": "starting", "pid": None}

    probe = _try_acquire_operation_guard()
    if probe is None:
        return _read_operation_metadata() or {"operation": "starting", "pid": None}

    try:
        OPERATION_LOCK.unlink(missing_ok=True)
    finally:
        _release_operation_guard(probe)
    return None


@contextmanager
def application_operation(operation="working", student_id=None):
    """Acquire a process-safe operation lease; nested same-thread calls reuse it."""
    _ensure_dirs()
    depth = getattr(_OPERATION_LOCAL, "depth", 0)
    if depth:
        _OPERATION_LOCAL.depth = depth + 1
        try:
            yield
        finally:
            _OPERATION_LOCAL.depth -= 1
        return

    if not _PROCESS_OPERATION_GUARD.acquire(blocking=False):
        active = _read_operation_metadata()
        label = (active or {}).get("operation", "another operation")
        raise RuntimeError(f"AI StudyMate is busy with {label}. Please wait until it finishes.")

    guard_handle = _try_acquire_operation_guard()
    if guard_handle is None:
        _PROCESS_OPERATION_GUARD.release()
        active = _read_operation_metadata()
        label = (active or {}).get("operation", "another operation")
        raise RuntimeError(f"AI StudyMate is busy with {label}. Please wait until it finishes.")

    payload = {
        "pid": os.getpid(),
        "thread_id": threading.get_ident(),
        "started_epoch": time.time(),
        "operation": operation,
        "student_id": student_id,
    }
    marker = None
    try:
        tmp = OPERATION_LOCK.with_name(f"operation-{os.getpid()}-{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, OPERATION_LOCK)
        OPERATIONS_DIR.mkdir(parents=True, exist_ok=True)
        marker = OPERATIONS_DIR / f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}.json"
        marker.write_text(json.dumps(payload), encoding="utf-8")
        _OPERATION_LOCAL.depth = 1
        touch_activity()
        yield
    finally:
        _OPERATION_LOCAL.depth = 0
        if marker is not None:
            marker.unlink(missing_ok=True)
        try:
            current = _read_operation_metadata()
            if current and current.get("pid") == os.getpid() and current.get("thread_id") == threading.get_ident():
                OPERATION_LOCK.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            touch_activity()
        except OSError:
            pass
        _release_operation_guard(guard_handle)
        _PROCESS_OPERATION_GUARD.release()


@contextmanager
def model_operation():
    """Protect a running model operation from idle shutdown."""
    with application_operation():
        ensure_ollama_running()
        yield


def main() -> int:
    command = sys.argv[1].lower() if len(sys.argv) > 1 else "status"
    if command == "ensure":
        ensure_ollama_running()
        print("Ollama is ready.")
        return 0
    if command == "touch":
        touch_activity()
        return 0
    if command == "status":
        owner = {}
        if OLLAMA_OWNER_FILE.exists():
            try:
                owner = json.loads(OLLAMA_OWNER_FILE.read_text(encoding="utf-8"))
            except Exception:
                owner = {}
        print(f"Ollama API: {'running' if ollama_ready() else 'stopped'}")
        print(f"AI StudyMate-owned Ollama PID: {owner.get('pid', 'none (external or stopped)')}")
        try:
            age = max(0, int(time.time() - float(ACTIVITY_FILE.read_text(encoding="utf-8").strip())))
            print(f"Last app activity: {age // 60} minute(s) ago")
        except Exception:
            print("Last app activity: not recorded")
        return 0
    print("Usage: python -m app.lifecycle [ensure|touch|status]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
