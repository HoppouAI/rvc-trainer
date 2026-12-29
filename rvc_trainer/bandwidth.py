"""Picks the sample rate from what is really in the recordings, the number in the file says nothing about that."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

SIZE = 2048
# (rate, first band only this rate can hold, the band right under it) in Hz
ABOVE = ((48000, (20300.0, 21600.0), (17000.0, 19500.0)), (40000, (16400.0, 17500.0), (12500.0, 15500.0)))
# a real voice fades out slowly, a cut from an mp3 or a video drops off a cliff
CLIFF_DB = 24.0
SILENT_DB = -95.0


def _level(spec: np.ndarray, freqs: np.ndarray, band: Tuple[float, float]) -> float:
    pick = (freqs >= band[0]) & (freqs < band[1])
    return float(10.0 * np.log10(spec[pick].mean() + 1e-14)) if pick.any() else -140.0


def highest_rate(audio: np.ndarray, rate: int, most_seconds: int = 120) -> int:
    """The smallest RVC sample rate that keeps everything in this mono recording."""
    if len(audio) < SIZE:
        return 32000
    window = np.hanning(SIZE)
    count = min(len(audio) // SIZE, most_seconds * rate // SIZE)
    starts = np.linspace(0, len(audio) - SIZE, count).astype(np.int64)
    freqs = np.fft.rfftfreq(SIZE, 1.0 / rate)
    power = np.concatenate([np.abs(np.fft.rfft(audio[starts[i : i + 256, None] + np.arange(SIZE)] * window)) ** 2 for i in range(0, count, 256)])
    power /= (window.sum() / 2.0) ** 2
    for option, over, under in ABOVE:
        if rate < over[1] * 2.0:
            continue
        # breaths and s sounds reach the highest, so only the brightest moments count
        bright = power[:, (freqs >= under[0]) & (freqs < under[1])].mean(1)
        top = power[np.argsort(bright)[-max(4, count // 20) :]].mean(0)
        a, b = _level(top, freqs, over), _level(top, freqs, under)
        if a > SILENT_DB and b - a < CLIFF_DB:
            return option
    return 32000


def choose(found: Iterable[Tuple[int, float]], offered: Sequence[int] = (32000, 40000, 48000)) -> int:
    """One rate for a whole voice from (rate, seconds) per recording, limited to what the pretrained model comes in."""
    found = sorted(found, reverse=True)
    total, run = sum(s for _, s in found), 0.0
    want = 40000
    for rate, seconds in found:
        run += seconds
        # half of the audio has to reach that high, or the voice learns the missing top as part of the singer
        if run >= total / 2.0:
            want = rate
            break
    lower: List[int] = [r for r in offered if r <= want]
    return max(lower) if lower else min(offered)
