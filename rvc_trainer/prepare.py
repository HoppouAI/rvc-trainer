"""Turns recordings into the numbers the training reads, cut into pieces of up to three seconds."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt
import soxr

from rvc_trainer.audio_files import clipping_per_minute, duration, read_blocks
from rvc_trainer.bandwidth import choose, highest_rate
from rvc_trainer.events import Reporter, TrainerError

LAYOUT = 1
FRAMES = 300
# how far the next piece starts inside the one before it, in frames of 10 ms
STEP = 270
LEAST = 60
QUIET_DB, GAP, EDGE = -42.0, 50, 15
MIN_TOTAL_SEC = 20.0
SILENT_CLIPS = 2
WIDTH = 768
F0_MIN, F0_MAX = 50.0, 1100.0


def fingerprint(files: Sequence[str], rate: int) -> str:
    h = hashlib.sha256(f"v{LAYOUT}|{rate}".encode())
    for path in files:
        st = os.stat(path)
        h.update(f"{path}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()


def pitch_steps(f0: np.ndarray) -> np.ndarray:
    """The 1 to 255 pitch scale of RVC, 1 is also what unvoiced frames get."""
    mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    return np.rint(np.clip((mel(f0) - mel(F0_MIN)) * 254.0 / (mel(F0_MAX) - mel(F0_MIN)) + 1.0, 1.0, 255.0)).astype(np.int64)


def pieces(audio: np.ndarray, rate: int) -> List[Tuple[int, int]]:
    """Start and end samples of the parts with sound in them."""
    hop = rate // 100
    count = len(audio) // hop
    if count < LEAST:
        return []
    power = np.square(audio[: count * hop]).reshape(count, hop).mean(1)
    loud = np.flatnonzero(10.0 * np.log10(np.convolve(power, np.ones(5) / 5.0, "same") + 1e-12) > QUIET_DB)
    if not len(loud):
        return []
    cuts = np.flatnonzero(np.diff(loud) > GAP)
    out = []
    for a, b in zip(loud[np.r_[0, cuts + 1]], loud[np.r_[cuts, len(loud) - 1]]):
        a, b = max(0, int(a) - EDGE), min(count, int(b) + 1 + EDGE)
        while b - a > FRAMES:
            out.append((a, a + FRAMES))
            a += STEP
        if b - a >= LEAST:
            out.append((a, b))
    return [(a * hop, b * hop) for a, b in out]


def level(audio: np.ndarray) -> np.ndarray:
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    return audio * (0.675 / peak + 0.25) if peak > 1e-4 else audio


def pick_rate(files: Sequence[str], offered: Sequence[int], check_stop: Callable[[], None]) -> int:
    found = []
    for path in files:
        try:
            for block, rate in read_blocks(path):
                check_stop()
                found.append((highest_rate(block, rate), len(block) / rate))
        except Exception as exc:
            if type(exc).__name__ == "StopRequested":
                raise
    return choose(found, offered)


def _summary(seconds: float, clips: int, clipped: float, total: float, missing: int) -> dict:
    if seconds < MIN_TOTAL_SEC:
        raise TrainerError("audio_too_short", f"Only {seconds:.0f} seconds of usable voice were found. Add more recordings, a few minutes is a good start.")
    warnings = []
    if seconds < 120.0:
        warnings.append({"code": "little_audio", "message": f"Only {seconds / 60:.1f} minutes of voice. It will train, but 5 minutes or more sounds better."})
    if clipped > 0.1 * total:
        warnings.append({"code": "clipping_audio", "message": f"{clipped / 60:.1f} minutes of the recordings are clipped (recorded too loud), the voice may pick up that distortion."})
    if missing:
        warnings.append({"code": "dropped_clips", "message": f"{missing} pieces were left out because the voice in them could not be read."})
    return {"seconds": round(seconds, 2), "clips": clips, "clipped_seconds": round(clipped, 1), "dropped_clips": missing, "warnings": warnings}


def prepare(files: List[str], folder: str, rate: int, embedder_path: str, pitch_path: str, device: str, half: bool,
            report: Reporter, check_stop: Callable[[], None]) -> dict:
    """Fills ``folder`` and returns a summary, right away when it already holds these recordings."""
    key, path = fingerprint(files, rate), os.path.join(folder, "summary.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        if summary.get("key") == key:
            for w in summary["warnings"]:
                report.warn(**w)
            report.progress("prepare", 1, 1, reused=True)
            return summary
    from rvc_trainer.core.rmvpe import RMVPE
    from rvc_trainer.embedder import ContentEncoder

    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    started, total = time.perf_counter(), max(1.0, sum(duration(p) for p in files))
    encoder, pitch = ContentEncoder.load(embedder_path).to(device), RMVPE.load(pitch_path).to(device)
    band = butter(5, 48, "highpass", fs=rate, output="sos")
    hop, rows, at = rate // 100, [], {"wave": 0, "phone": 0, "f0": 0}
    seconds = heard = clipped = 0.0
    missing = 0
    out = {k: open(os.path.join(folder, k + ".bin"), "wb") for k in at}

    def add(clip: np.ndarray, source: int) -> float:
        low = soxr.resample(clip, rate, 16000, quality="VHQ").astype(np.float32)
        phone = encoder.extract(low, half)
        f0 = pitch.infer_100hz(low, len(clip) // hop)[0].astype(np.float32)
        frames = min(FRAMES, len(clip) // hop, 2 * len(phone), len(f0))
        if frames < LEAST or not np.isfinite(phone).all():
            return 0.0
        phone = phone[: (frames + 1) // 2]
        rows.append({"file": source, "frames": frames, **at})
        for k, v in (("wave", clip[: frames * hop].astype(np.float32)), ("phone", phone.astype(np.float16)), ("f0", f0[:frames])):
            v.tofile(out[k])
            at[k] += len(v)
        return frames / 100.0

    try:
        for n, name in enumerate(files):
            try:
                for block, own in read_blocks(name):
                    check_stop()
                    length = len(block) / own
                    if clipping_per_minute(block, own) > 20.0:
                        clipped += length
                    if own != rate:
                        block = soxr.resample(block, own, rate, quality="VHQ")
                    if len(block) > rate // 4:
                        block = level(sosfiltfilt(band, block)).astype(np.float32)
                    found, reached = pieces(block, rate), 0
                    for i, (a, b) in enumerate(found):
                        check_stop()
                        got = add(block[a:b], n)
                        if got:
                            seconds += got - max(0, reached - a) / rate
                            reached = b
                        missing += not got
                        done = heard + length * (i + 1) / len(found)
                        spent = time.perf_counter() - started
                        report.progress("prepare", int(min(done, total)), int(total), note="seconds of audio",
                                        seconds_left=round(spent / max(done, 1e-6) * max(0.0, total - done), 1), clips=len(rows))
                    heard += length
            except Exception as exc:
                if type(exc).__name__ in ("StopRequested", "OutOfMemoryError") or isinstance(exc, (MemoryError, OSError)) and getattr(exc, "errno", 0) == 28:
                    raise
                report.note(f"{name}: {exc}")
                report.warn("unreadable_file", f"Skipped {os.path.basename(name)}, it could not be read as audio.")
        if not rows:
            raise TrainerError("no_audio", "No voice was found in these files. Check that they play and are not silent.")
        summary = _summary(seconds, len(rows), clipped, total, missing)
        # a little silence teaches the voice to be quiet when nobody sings
        for _ in range(SILENT_CLIPS):
            add(np.zeros(FRAMES * hop, dtype=np.float32), -1)
    finally:
        for f in out.values():
            f.close()
    for w in summary["warnings"]:
        report.warn(**w)
    summary.update(key=key, rate=rate, rows=rows, files=len(files), prepare_seconds=round(time.perf_counter() - started, 2))
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(summary, f)
    os.replace(path + ".tmp", path)
    report.progress("prepare", 1, 1, reused=False)
    return summary
