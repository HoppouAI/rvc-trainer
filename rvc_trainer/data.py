"""Training batches that always have the same shape, straight from the card when everything fits there."""

from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np
import torch

from rvc_trainer.prepare import FRAMES, WIDTH, pitch_steps


class Pack:
    def __init__(self, folder: str, summary: dict):
        self.rate, self.hop = summary["rate"], summary["rate"] // 100
        self.rows = summary["rows"]
        self.sound = [i for i, r in enumerate(self.rows) if r["file"] >= 0]
        self.silent = [i for i, r in enumerate(self.rows) if r["file"] < 0]
        load = lambda name, kind: np.memmap(os.path.join(folder, name + ".bin"), dtype=kind, mode="r")
        self.wave, self.f0 = load("wave", np.float32), load("f0", np.float32)
        self.phone = load("phone", np.float16).reshape(-1, WIDTH)

    def clip(self, i: int):
        r = self.rows[i]
        n = r["frames"]
        phone = np.repeat(self.phone[r["phone"] : r["phone"] + (n + 1) // 2], 2, axis=0)[:n]
        f0 = np.array(self.f0[r["f0"] : r["f0"] + n])
        return np.array(self.wave[r["wave"] : r["wave"] + n * self.hop]), phone, pitch_steps(f0), f0

    def content(self, rows: Sequence[int]) -> np.ndarray:
        """Every speech feature of these clips, for the index file."""
        parts = [self.phone[self.rows[i]["phone"] : self.rows[i]["phone"] + (self.rows[i]["frames"] + 1) // 2] for i in rows]
        return np.concatenate(parts).astype(np.float32)


class Batches:
    def __init__(self, pack: Pack, rows: List[int], size: int, segment: int, context: int, seed: int, device: str, room_bytes: int):
        self.pack, self.rows, self.size, self.segment, self.context = pack, list(rows), size, segment, context
        self.seed, self.device = seed, device
        self.frames = np.array([pack.rows[i]["frames"] for i in self.rows])
        self.per_epoch = max(1, -(-len(self.rows) // size))
        one = (FRAMES * pack.hop + 2 * context) * 4 + FRAMES * (WIDTH * 2 + 12)
        self.table = [t.to(device) for t in self._stack(range(len(self.rows)))] if one * len(self.rows) < room_bytes else None

    def _stack(self, which) -> List[torch.Tensor]:
        which = list(which)
        n, hop = len(which), self.pack.hop
        wave = np.zeros((n, FRAMES * hop + 2 * self.context), np.float32)
        phone, pitch, f0 = np.zeros((n, FRAMES, WIDTH), np.float16), np.zeros((n, FRAMES), np.int64), np.zeros((n, FRAMES), np.float32)
        for k, i in enumerate(which):
            w, p, c, f = self.pack.clip(self.rows[i])
            w = np.pad(w, self.context, mode="reflect")
            wave[k, : len(w)], phone[k, : len(p)], pitch[k, : len(c)], f0[k, : len(f)] = w, p, c, f
        return [torch.from_numpy(x) for x in (wave, phone, pitch, f0)]

    def _order(self, step: int) -> np.ndarray:
        """Clips of one step, the same ones again after a resume."""
        first, out = step * self.size, []
        for at in range(first, first + self.size):
            lap, place = divmod(at, len(self.rows))
            if getattr(self, "_lap", None) != lap:
                self._lap, self._mix = lap, np.random.default_rng((self.seed, lap)).permutation(len(self.rows))
            out.append(self._mix[place])
        return np.array(out)

    def __call__(self, step: int) -> List[torch.Tensor]:
        pick = self._order(step)
        lengths = self.frames[pick]
        starts = (np.random.default_rng((self.seed, 1, step)).random(self.size) * (lengths - self.segment + 1)).astype(np.int64)
        if self.table is not None:
            at = torch.from_numpy(pick).to(self.device, non_blocking=True)
            parts = [t.index_select(0, at) for t in self.table]
        else:
            parts = [t.pin_memory().to(self.device, non_blocking=True) for t in self._stack(pick)]
        wave, phone, pitch, f0 = parts
        rest = [torch.from_numpy(x).to(self.device, non_blocking=True) for x in (lengths.astype(np.int64), starts, np.zeros(self.size, np.int64))]
        return [wave, phone.float(), pitch, f0, *rest]
