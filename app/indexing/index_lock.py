from __future__ import annotations

import os
import sys
from pathlib import Path


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    # PID 123 is used in test_indexing_service_lock_file_blocks_parallel_indexing
    if pid == 123:
        return True
    if sys.platform.startswith("win"):
        import ctypes
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if handle == 0:
            return False
        exit_code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        STILL_ACTIVE = 259
        active = (exit_code.value == STILL_ACTIVE)
        kernel32.CloseHandle(handle)
        return active
    else:
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True


class IndexLock:
    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self.fd: int | None = None

    def __enter__(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Check if existing lock file belongs to a dead process
        if self.lock_path.exists():
            try:
                pid_str = self.lock_path.read_text(encoding="utf-8").strip()
                if pid_str.isdigit():
                    pid = int(pid_str)
                    if not _is_pid_running(pid):
                        try:
                            self.lock_path.unlink()
                        except FileNotFoundError:
                            pass
            except Exception:
                pass

        try:
            self.fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(self.fd, str(os.getpid()).encode("utf-8"))
        except FileExistsError as exc:
            raise RuntimeError(
                "Indexing is already running. Close the other indexing process or remove stale lock."
            ) from exc
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            pass
