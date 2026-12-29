"""Decides when a voice is done, from clips it never trained on, or from the smoothed loss when no clip can be spared."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

# the discriminators know the training clips by heart somewhere between these two
MEMORY_LOW, MEMORY_HIGH = 0.4, 0.8


class Detector:
    def __init__(self, patience: int, min_steps: int, min_gain: float = 0.004, max_rise: float = 0.01, smooth: int = 3, rises: int = 4):
        self.patience, self.min_steps = int(patience), int(min_steps)
        self.min_gain, self.max_rise, self.smooth, self.rises_to_stop = float(min_gain), float(max_rise), int(smooth), int(rises)
        self.recent: List[List[float]] = []
        self.reference: Optional[List[float]] = None
        self.memory: Optional[float] = None
        self.gain_step = self.rises = 0
        self.best_score, self.best_step, self.kept_step = float("inf"), -1, -1

    def add(self, step: int, scores: Sequence[float], memorizing: Optional[float] = None) -> dict:
        """``scores`` are per held out clip, or a single training loss for voices too small to hold clips out."""
        self.recent = [*self.recent, [float(s) for s in scores]][-self.smooth :]
        now = np.mean(self.recent, axis=0)
        score = float(now.mean())
        if memorizing is not None:
            self.memory = memorizing if self.memory is None else 0.7 * self.memory + 0.3 * memorizing
        if score < self.best_score:
            self.best_score, self.best_step = score, int(step)
        risk = 0.0 if self.memory is None else float(np.clip((self.memory - MEMORY_LOW) / (MEMORY_HIGH - MEMORY_LOW), 0.0, 1.0))
        # equal scores go to the later step while it still learns, and to the earlier one once it memorizes
        slack = self.min_gain * (1.0 - risk)
        keep = score <= self.best_score * (1.0 + slack)
        if keep:
            self.kept_step = int(step)
        verdict = "improving"
        if self.reference is None:
            self.reference, self.gain_step = now.tolist(), int(step)
        else:
            gain = np.asarray(self.reference) - now
            level = float(np.mean(self.reference))
            # how sure the change is, one odd clip cannot decide it
            noise = float(gain.std(ddof=1) / np.sqrt(len(gain))) if len(gain) > 1 else 0.0
            if gain.mean() > max(self.min_gain * level, noise):
                self.reference, self.gain_step, self.rises = now.tolist(), int(step), 0
            elif score > self.best_score * (1.0 + self.max_rise) and -gain.mean() > 2.0 * noise:
                self.rises, verdict = self.rises + 1, "worse"
            else:
                self.rises, verdict = 0, "flat"
        # no point in waiting as long when the only thing left to learn is the training clips
        patience = self.patience * (1.0 - 0.5 * risk)
        stop = ""
        if step >= self.min_steps:
            if self.rises >= self.rises_to_stop:
                stop = "overtraining"
            elif step - self.gain_step >= patience:
                stop = "no_longer_improving"
        return {"score": score, "raw_score": float(np.mean(scores)), "keep": keep, "kept_step": self.kept_step, "best_score": self.best_score,
                "best_step": self.best_step, "verdict": verdict, "memorizing": self.memory, "steps_without_gain": int(step) - self.gain_step,
                "patience": int(patience), "stop": stop}

    def state_dict(self) -> dict:
        return dict(self.__dict__)

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update({k: v for k, v in state.items() if k in self.__dict__ and k not in ("patience", "min_steps")})
