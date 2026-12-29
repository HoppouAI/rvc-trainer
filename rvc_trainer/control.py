"""Clean stops that also work on Windows: a stop file, a line on stdin, or Ctrl+C."""

from __future__ import annotations

import os
import signal
import threading
import time

from rvc_trainer.events import TrainerError


def _waiting_input() -> bytes | None:
    """What already arrived on stdin, empty when nothing did, None once it is closed."""
    if os.name != "nt":
        import select

        if not select.select([0], [], [], 0.0)[0]:
            return b""
        return os.read(0, 4096) or None
    import ctypes
    import msvcrt

    # a blocked read on a windows pipe freezes every dll that looks at stdin while loading, so peek first
    ready = ctypes.c_ulong(0)
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(0))
    if not ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(ready), None):
        return None
    return os.read(0, min(4096, ready.value)) if ready.value else b""


class StopRequested(Exception):
    """Raised between steps once a stop was asked for."""


class StopControl:
    def __init__(self, stop_file: str, watch_stdin: bool = False):
        self.stop_file = stop_file
        self.reason = ""
        self._event = threading.Event()
        # a leftover file from the last run would stop this one right away
        if os.path.exists(stop_file):
            os.remove(stop_file)
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self._on_signal)
        if watch_stdin:
            threading.Thread(target=self._read_stdin, daemon=True).start()

    def _on_signal(self, signum, frame) -> None:
        # a second Ctrl+C means now
        if self._event.is_set():
            raise KeyboardInterrupt
        self.request("signal")

    def _read_stdin(self) -> None:
        held = b""
        try:
            while True:
                chunk = _waiting_input()
                if chunk is None:
                    return
                if not chunk:
                    time.sleep(0.25)
                    continue
                *lines, held = (held + chunk).split(b"\n")
                if any(line.strip().lower() in (b"stop", b"quit", b"exit") for line in lines):
                    self.request("stdin")
                    return
        except (OSError, ValueError):
            return

    def request(self, reason: str) -> None:
        self.reason = self.reason or reason
        self._event.set()

    def requested(self) -> bool:
        if not self._event.is_set() and os.path.exists(self.stop_file):
            self.request("stop file")
        return self._event.is_set()

    def check(self) -> None:
        if self.requested():
            raise StopRequested(self.reason)

    def clear(self) -> None:
        if os.path.exists(self.stop_file):
            try:
                os.remove(self.stop_file)
            except OSError:
                pass


class WorkLock:
    """Keeps two runs out of one work folder, the system drops the lock when the process dies."""

    def __init__(self, path: str):
        self.file = open(path, "a+")
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise TrainerError("work_folder_busy", "Another training run is already using this work folder.") from None

    def close(self) -> None:
        self.file.close()
