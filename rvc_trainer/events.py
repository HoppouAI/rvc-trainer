"""Progress as JSON lines on stdout, everything meant for people goes to stderr."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time

FORMAT_VERSION = 1

EXIT_CODES = {
    "bad_arguments": 2,
    "no_gpu": 10,
    "gpu_too_small": 11,
    "gpu_busy": 12,
    "gpu_not_supported": 13,
    "out_of_memory": 14,
    "no_audio": 20,
    "audio_too_short": 21,
    "no_pretrained": 23,
    "download_failed": 30,
    "disk_full": 31,
    "work_folder_busy": 32,
    "training_diverged": 40,
    "internal": 1,
}


class TrainerError(Exception):
    """Something the person can act on, with a code the calling app can switch on."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    @property
    def exit_code(self) -> int:
        return EXIT_CODES.get(self.code, 1)


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return round(value, 5) if math.isfinite(value) else None
    return value


class Reporter:
    """Writes events to the real stdout and to a log file, and moves every other print to stderr."""

    def __init__(self, log_path: str | None = None):
        self._lock = threading.Lock()
        self._log = None
        self._last_note = 0.0
        sys.stdout.flush()
        self._out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
        # c libraries print to fd 1 directly, so the fd itself has to move too
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        if log_path:
            self.log_to(log_path)

    def log_to(self, path: str) -> None:
        self._log = open(path, "a", encoding="utf-8", newline="\n")

    def emit(self, event: str, **fields) -> None:
        line = json.dumps(_clean({"event": event, "time": time.time(), **fields}), ensure_ascii=False, allow_nan=False)
        with self._lock:
            for stream in (self._out, self._log):
                if stream is None:
                    continue
                try:
                    stream.write(line + "\n")
                    stream.flush()
                except OSError:
                    # the app reading us went away, training should still finish
                    pass

    def note(self, text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    def warn(self, code: str, message: str) -> None:
        self.note(f"warning: {message}")
        self.emit("warning", code=code, message=message)

    def progress(self, stage: str, step: int, total: int, note: str = "", **fields) -> None:
        percent = 100.0 * step / total if total else 0.0
        self.emit("progress", stage=stage, step=int(step), total=int(total), percent=round(percent, 2), **fields)
        now = time.monotonic()
        if note and (now - self._last_note > 5.0 or step >= total):
            self._last_note = now
            self.note(f"[{stage}] {step}/{total} {note}")
