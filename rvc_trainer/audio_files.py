"""Finds and decodes training recordings, long files come out in blocks so memory stays flat."""

from __future__ import annotations

import glob
import os
from typing import Iterator, List, Sequence, Tuple

import numpy as np
import soundfile as sf

AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".aac", ".aif", ".aiff", ".wma", ".webm", ".mp4", ".mka")
BLOCK_SEC = 600.0
CUT_SEARCH_SEC = 20.0
AV_RATE = 48000


def find_audio(inputs: Sequence[str]) -> List[str]:
    found: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for root, _, names in os.walk(item):
                found += [os.path.join(root, n) for n in names if n.lower().endswith(AUDIO_EXTS)]
        elif os.path.isfile(item):
            found.append(item)
        else:
            found += [p for p in glob.glob(item, recursive=True) if os.path.isfile(p)]
    return sorted({os.path.abspath(p) for p in found})


def duration(path: str) -> float:
    try:
        return float(sf.info(path).duration)
    except Exception:
        pass
    try:
        import av

        with av.open(path) as box:
            stream = box.streams.audio[0]
            if stream.duration:
                return float(stream.duration * stream.time_base)
            return float(box.duration or 0) / 1e6
    except Exception:
        return 0.0


def _mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    mixed = x.mean(axis=1)
    # out of phase stereo cancels itself, one side alone is the real recording
    side = x[:, 0]
    if np.sqrt(np.mean(mixed**2) + 1e-12) < 0.1 * np.sqrt(np.mean(side**2) + 1e-12):
        return side.copy()
    return mixed


def _chunks_soundfile(f: sf.SoundFile) -> Iterator[np.ndarray]:
    while True:
        x = f.read(f.samplerate * 30, dtype="float32", always_2d=True)
        if not len(x):
            return
        yield _mono(x)


def _chunks_av(box) -> Iterator[np.ndarray]:
    import av

    stream = box.streams.audio[0]
    layout = stream.codec_context.layout
    # some aac files play at twice the rate their header says, a fixed rate avoids the guess
    to_float = av.AudioResampler(format="flt", layout=layout, rate=AV_RATE)
    channels = layout.nb_channels
    held, count = [], 0
    for frame in box.decode(stream):
        for out in to_float.resample(frame):
            x = out.to_ndarray().reshape(-1, channels)
            held.append(x)
            count += len(x)
        if count >= AV_RATE * 30:
            yield _mono(np.concatenate(held))
            held, count = [], 0
    held += [out.to_ndarray().reshape(-1, channels) for out in to_float.resample(None)]
    if held:
        yield _mono(np.concatenate(held))


def _quiet_cut(x: np.ndarray, sr: int, limit: int) -> int:
    hop = max(1, sr // 100)
    start = max(0, limit - int(CUT_SEARCH_SEC * sr))
    n = (limit - start) // hop
    power = np.square(x[start : start + n * hop]).reshape(n, hop).mean(axis=1)
    smooth = np.convolve(power, np.ones(21) / 21.0, mode="same")
    return start + int(np.argmin(smooth[10 : n - 10]) + 10) * hop


def _group(chunks: Iterator[np.ndarray], sr: int) -> Iterator[np.ndarray]:
    limit = int(BLOCK_SEC * sr)
    held = np.zeros(0, dtype=np.float32)
    for chunk in chunks:
        held = np.concatenate([held, chunk])
        # a short tail is kept with the block before it
        while len(held) > limit + sr * 60:
            cut = _quiet_cut(held, sr, limit)
            yield held[:cut]
            held = held[cut:]
    if len(held):
        yield held


def read_blocks(path: str) -> Iterator[Tuple[np.ndarray, int]]:
    """Mono float32 blocks of about ten minutes at the file's own rate, cut where it is quiet."""
    try:
        f = sf.SoundFile(path)
    except Exception:
        f = None
    if f is not None:
        with f:
            for block in _group(_chunks_soundfile(f), f.samplerate):
                yield np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0), f.samplerate
        return
    import av

    with av.open(path) as box:
        if not box.streams.audio:
            raise ValueError("there is no audio in this file")
        for block in _group(_chunks_av(box), AV_RATE):
            yield np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0), AV_RATE


def clipping_per_minute(x: np.ndarray, sr: int) -> float:
    """Flat tops per minute, still visible after the file was turned down."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak < 0.05:
        return 0.0
    flat = np.abs(x) >= 0.999 * peak
    # two or three samples at the top is normal for limited audio, longer is real clipping
    runs = flat[3:] & flat[2:-1] & flat[1:-2] & flat[:-3]
    starts = int(np.count_nonzero(runs[1:] & ~runs[:-1]))
    return starts / max(len(x) / sr / 60.0, 1e-6)
