"""The whole job: check the card, prepare the recordings, train, judge, and write the voice."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
import json
import os
import re
import time
from typing import List, Optional
import zipfile

import numpy as np

from rvc_trainer.control import StopControl, StopRequested
from rvc_trainer.events import Reporter, TrainerError
from rvc_trainer.hardware import MB, pick_card
from rvc_trainer.hub import ASSETS, ModelStore

import torch  # noqa: E402

PRESETS = {
    "quick": {"steps": 1500, "patience": 600},
    "balanced": {"steps": 3000, "patience": 1200},
    "best": {"steps": 6000, "patience": 2400},
}
NEEDS_FREE_MB = 3800
# left alone for the desktop and for what cuda takes outside of torch
SPARE_MB = 900
LOG_EVERY = 20
SAVE_EVERY_SEC = 300.0
MIN_STEPS = 600


@dataclass
class Settings:
    name: str
    inputs: List[str]
    work: str
    models: str
    pretrained: str = "original"
    pretrained_folder: str = ""
    rate: int = 0
    preset: str = "balanced"
    steps: int = 0
    batch_size: int = 8
    lr_scale: float = 1.0
    seed: int = 42
    eval_every: int = 100
    patience: int = 0
    early_stop: bool = True
    precision: str = "auto"
    gpu: Optional[int] = None
    ignore_minimum: bool = False
    fresh: bool = False
    zipped: bool = False

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise TrainerError("bad_arguments", f"Unknown preset {self.preset}, pick one of {', '.join(PRESETS)}.")
        self.steps = self.steps or PRESETS[self.preset]["steps"]
        self.patience = self.patience or PRESETS[self.preset]["patience"]
        self.name = self.name.strip()
        if not self.name:
            raise TrainerError("bad_arguments", "The voice needs a name.")

    @property
    def file_name(self) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", self.name).strip(" .") or "voice"


class Trainer:
    def __init__(self, settings: Settings, report: Reporter, control: StopControl):
        self.s, self.report, self.control = settings, report, control
        self.work = os.path.abspath(settings.work)
        self.store = ModelStore(settings.models, settings.pretrained_folder)
        self.checkpoint = os.path.join(self.work, "checkpoint.pt")
        self.started, self.times = time.perf_counter(), {}
        self.step, self.best, self.last_eval, self.run_steps = 0, None, {}, 0

    def run(self) -> dict:
        s, report = self.s, self.report
        self.card = pick_card(s.gpu, s.ignore_minimum)
        self.device = f"cuda:{self.card['index']}"
        torch.cuda.set_device(self.card["index"])
        # bf16 is as quick but leaves audible noise in the quiet parts, so it is never picked
        self.precision = ("fp16" if "fp16" in self.card["precisions"] else "fp32") if s.precision == "auto" else s.precision
        free = self.card["free_mb"]
        if free < NEEDS_FREE_MB:
            text = (f"Only {free / 1024:.1f} GB of the {self.card['name']} is free and training needs about {NEEDS_FREE_MB / 1024:.1f} GB. "
                    "Close games or other apps that use the graphics card.")
            if not s.ignore_minimum:
                raise TrainerError("gpu_busy", text)
            report.warn("gpu_busy", text)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        # windows quietly spills into normal memory instead of failing, this makes it fail so the batch gets smaller
        torch.cuda.set_per_process_memory_fraction(max(0.1, min(1.0, (free - SPARE_MB) / self.card["total_mb"])))
        report.emit("start", name=s.name, preset=s.preset, steps=s.steps, batch_size=s.batch_size, precision=self.precision, card=self.card,
                    work_folder=self.work, stop_file=self.control.stop_file, pid=os.getpid(), from_voice=False)
        status, reason = "stopped", ""
        try:
            for stage in (self._download, self._prepare, self._setup):
                self._timed(stage)
            status, reason = self._timed(self._train)
        except StopRequested as stop:
            reason = str(stop)
        return self._finish(status, reason)

    def _timed(self, stage):
        t0 = time.perf_counter()
        try:
            return stage()
        finally:
            self.times[stage.__name__.strip("_")] = round(time.perf_counter() - t0, 2)

    def _download(self) -> None:
        for asset in self.store.missing():
            last = [0.0]

            def tick(have: int, total: int) -> None:
                self.control.check()
                if time.monotonic() - last[0] > 0.5 or have == total:
                    last[0] = time.monotonic()
                    self.report.progress("download", have, total, note=asset.path, file=asset.path)

            self.store.fetch(asset.key, tick)
        self.paths = {k: str(self.store.path(k)) for k in ASSETS}

    def _prepare(self) -> None:
        from rvc_trainer.audio_files import find_audio
        from rvc_trainer.bases import installed
        from rvc_trainer.prepare import pick_rate, prepare

        s, files = self.s, find_audio(self.s.inputs)
        if not files:
            raise TrainerError("no_audio", "No audio files were found in what was given.")
        offered = {b.rate: b for b in installed(str(self.store.bases)) if b.key == s.pretrained}
        if not offered:
            raise TrainerError("no_pretrained", f"The pretrained model {s.pretrained} is not installed.")
        rate = s.rate or pick_rate(files, sorted(offered), self.control.check)
        if rate not in offered:
            raise TrainerError("no_pretrained", f"{next(iter(offered.values())).name} is not installed for {rate // 1000}k.")
        self.base = offered[rate]
        self.folder = os.path.join(self.work, "prepared")
        self.dataset = prepare(files, self.folder, rate, self.paths["embedder"], self.paths["pitch"], self.device, self.precision == "fp16",
                               self.report, self.control.check)
        gc.collect()
        torch.cuda.empty_cache()
        shown = {k: v for k, v in self.dataset.items() if k not in ("key", "warnings", "rows")}
        self.report.emit("dataset", **shown, auto_rate=not s.rate, pretrained=self.base.name)

    def _setup(self) -> None:
        from rvc_trainer.bases import load
        from rvc_trainer.core.bank import Bank
        from rvc_trainer.core.spectral import Spectral
        from rvc_trainer.core.synthesizer import RATES
        from rvc_trainer.data import Pack
        from rvc_trainer.detector import Detector
        from rvc_trainer.signals import hold_out

        s = self.s
        self.report.progress("setup", 0, 1)
        torch.manual_seed(s.seed)
        self.pack = Pack(self.folder, self.dataset)
        train, held = hold_out(len(self.pack.sound))
        self.train_rows, self.held = [self.pack.sound[i] for i in train], [self.pack.sound[i] for i in held]
        if not held:
            self.report.warn("no_held_out", "There is too little audio to keep some back, so the run judges itself by its training loss.")
        r = RATES[self.base.rate]
        self.spectral = Spectral(self.base.rate, r["n_fft"], r["hop"], r["mels"]).to(self.device)
        _, self.net_g, self.net_d = load(self.base.path)
        self.net_g, self.net_d = self.net_g.to(self.device), self.net_d.to(self.device)
        self.ema_g = copy.deepcopy(self.net_g).requires_grad_(False)
        self.bank_g, self.bank_e, self.bank_d = (Bank(n) for n in (self.net_g, self.ema_g, self.net_d))
        lr = 1e-4 * s.lr_scale
        self.optim_g, self.optim_d = (
            torch.optim.AdamW(b.leaves, lr, betas=(0.8, 0.99), eps=1e-9, fused=True) for b in (self.bank_g, self.bank_d)
        )
        self._make_batches(s.batch_size)
        self._make_step()
        self.detector = Detector(s.patience, min(MIN_STEPS, s.steps))
        clips = lambda rows: [tuple(torch.from_numpy(np.asarray(x, np.int64 if i == 2 else np.float32)).to(self.device) for i, x in enumerate(self.pack.clip(n))) for n in rows]
        self.held_clips = clips(self.held)
        self.seen_clips = clips(self.train_rows[:: max(1, len(self.train_rows) // max(1, len(held)))][: len(held)])
        self._resume()
        self.report.progress("setup", 1, 1, train_seconds=sum(self.pack.rows[i]["frames"] for i in self.train_rows) / 100.0, held_out_clips=len(held),
                             held_out_seconds=sum(self.pack.rows[i]["frames"] for i in self.held) / 100.0, resumed_at_step=self.step)

    def _make_batches(self, size: int) -> None:
        from rvc_trainer.data import Batches

        room = max(0, torch.cuda.mem_get_info()[0] - (NEEDS_FREE_MB + 1000) * MB)
        self.batches = Batches(self.pack, self.train_rows + self.pack.silent, size, self.net_g.segment, self.spectral.pad, self.s.seed, self.device, room)

    def _make_step(self) -> None:
        from rvc_trainer.step import TrainStep

        self.stepper = TrainStep(self.net_g, self.net_d, self.bank_g, self.bank_e, self.bank_d, self.optim_g, self.optim_d, self.spectral, self.precision, self.device, note=self.report.note)

    def _judge(self, loss: Optional[float]) -> dict:
        from rvc_trainer.signals import listen, memorizing

        extra = {}
        if self.held:
            held = listen(self.ema_g, self.net_d, self.spectral, self.held_clips, self.precision == "fp16")
            seen = listen(self.ema_g, self.net_d, self.spectral, self.seen_clips, self.precision == "fp16", self.precision == "fp16")
            result = self.detector.add(self.step, held["mel"], memorizing(seen, held))
            extra["seen_score"] = float(np.mean(seen["mel"]))
        elif loss is None:
            return {"stop": ""}
        else:
            result = self.detector.add(self.step, [loss])
        if not np.isfinite(result["raw_score"]):
            raise TrainerError("training_diverged", "The training became unstable. Try again with a lower learning speed.")
        if result["keep"]:
            self.best = {"step": self.step, "weights": {k: v.detach().to("cpu", copy=True) for k, v in self.ema_g.state_dict().items()}}
        self.last_eval = result
        self.report.emit("eval", step=self.step, **result, **extra)
        return result

    def _resume_key(self) -> str:
        s = self.s
        return json.dumps([s.name, s.steps, s.batch_size, s.lr_scale, s.seed, s.eval_every, self.base.key, self.base.rate, self.dataset["key"]])

    def _save(self) -> None:
        state = {"key": self._resume_key(), "step": self.step, "best": self.best, "last_eval": self.last_eval, "detector": self.detector.state_dict(),
                 "scaler": self.stepper.state_dict(), "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                 **{k: getattr(self, k).state_dict() for k in ("net_g", "ema_g", "net_d")},
                 "optim_g": self.bank_g.optimizer_state(self.optim_g), "optim_d": self.bank_d.optimizer_state(self.optim_d)}
        # written aside and swapped in, a crash while saving cannot ruin the old one
        torch.save(state, self.checkpoint + ".tmp")
        os.replace(self.checkpoint + ".tmp", self.checkpoint)
        self.saved_at, self.saved_step = time.monotonic(), self.step

    def _resume(self) -> None:
        self.saved_at, self.saved_step = time.monotonic(), -1
        if self.s.fresh or not os.path.isfile(self.checkpoint):
            return
        try:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        except Exception as exc:
            self.report.warn("bad_checkpoint", f"The saved progress could not be read ({exc}), starting over.")
            return
        if state["key"] != self._resume_key():
            self.report.warn("settings_changed", "The recordings or settings changed since the last run, starting over.")
            return
        for k in ("net_g", "ema_g", "net_d"):
            getattr(self, k).load_state_dict(state[k])
        self.bank_g.load_optimizer_state(self.optim_g, state["optim_g"])
        self.bank_d.load_optimizer_state(self.optim_d, state["optim_d"])
        self.stepper.load_state_dict(state["scaler"])
        self.detector.load_state_dict(state["detector"])
        self.step, self.best, self.last_eval = state["step"], state["best"], state["last_eval"]
        self.saved_step = self.step
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def _less_memory(self) -> None:
        size = self.batches.size
        if size <= 1:
            raise TrainerError("out_of_memory", "The graphics card ran out of memory. Close other apps that use it.")
        self.report.warn("out_of_memory", f"The card ran out of memory, going on with {size // 2} clips at a time instead of {size}.")
        self.stepper = self.batches = None
        for o in (self.optim_g, self.optim_d):
            o.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        self._make_batches(size // 2)
        self._make_step()

    def _train(self) -> tuple:
        from rvc_trainer.step import METRICS

        s, began, t0 = self.s, self.step, time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        total, count, clock = None, 0, time.perf_counter()
        window: List[float] = []
        ended = False
        try:
            while self.step < s.steps:
                self.control.check()
                lr = 1e-4 * s.lr_scale * 0.999875 ** (self.step // self.batches.per_epoch)
                try:
                    out = self.stepper(self.batches(self.step), lr, lr, max(0.001, 1.0 / (self.step + 2)))
                except torch.OutOfMemoryError:
                    self._less_memory()
                    total, count = None, 0
                    continue
                self.step += 1
                self.run_steps = self.step - began
                total, count = (out if total is None else total + out), count + 1
                last = self.step == s.steps
                if self.step % LOG_EVERY == 0 or last:
                    m = dict(zip(METRICS, (total / count).tolist()))
                    now = time.perf_counter()
                    ms, clock, total, count = 1000.0 * (now - clock) / count, now, None, 0
                    window.append(m["loss_g"])
                    self._log(m, ms, t0)
                    if self.precision == "fp16" and m["skipped"] > 0.5 and self.run_steps > 100:
                        self.report.warn("fp16_unstable", "Half precision keeps overflowing on this card, going on in full precision.")
                        self.precision, self.stepper = "fp32", None
                        self._make_step()
                    elif not np.isfinite(m["loss_g"]) and self.precision != "fp16":
                        raise TrainerError("training_diverged", "The training became unstable. Try again with a lower learning speed.")
                if self.step % s.eval_every == 0 or last:
                    stop = self._judge(float(np.mean(window)) if window else None)["stop"]
                    window = []
                    if stop and s.early_stop and not last:
                        ended = True
                        return "stopped_early", stop
                if time.monotonic() - self.saved_at > SAVE_EVERY_SEC:
                    self._save()
            ended = True
            return "finished", "all_steps_done"
        finally:
            self.train_peak = torch.cuda.max_memory_reserved() // MB
            if (ended or self.control.requested()) and self.saved_step != self.step:
                self._save()

    def _log(self, m: dict, ms: float, t0: float) -> None:
        free, total = torch.cuda.mem_get_info()
        left = (time.perf_counter() - t0) / max(1, self.run_steps) * (self.s.steps - self.step)
        self.report.progress(
            "train", self.step, self.s.steps, note=f"mel {m['mel']:.2f}, {ms:.0f} ms per step", epoch=1 + self.step // self.batches.per_epoch,
            seconds_left=round(left, 1), ms_per_step=round(ms, 1), losses={k: m[k] for k in ("loss_g", "loss_d", "adv", "features", "mel", "kl")},
            skipped_steps=m["skipped"], memory={"used_mb": torch.cuda.memory_reserved() // MB, "card_free_mb": free // MB, "card_total_mb": total // MB},
        )

    @staticmethod
    def _pack(*files: str) -> str:
        """Puts the voice and its index into one zip, apps that take a single file want it like that."""
        path = os.path.splitext(files[0])[0] + ".zip"
        with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED) as z:
            for name in files:
                z.write(name, os.path.basename(name))
        os.replace(path + ".part", path)
        for name in files:
            os.remove(name)
        return path

    def _finish(self, status: str, reason: str) -> dict:
        from rvc_trainer.export import save_voice, voice_file
        from rvc_trainer.index_file import write_index

        result = {"status": status, "reason": reason, "voice_pth": None, "voice_index": None}
        if self.step > 0:
            self.report.progress("finish", 0, 1)
            step = self.best["step"] if self.best else self.step
            weights = self.best["weights"] if self.best else self.ema_g.state_dict()
            os.makedirs(os.path.join(self.work, "voice"), exist_ok=True)
            pth = os.path.join(self.work, "voice", self.s.file_name + ".pth")
            save_voice(pth, voice_file(weights, self.base.rate, self.s.name, step, -(-step // self.batches.per_epoch), self.dataset["seconds"]))
            index = os.path.splitext(pth)[0] + ".index"
            write_index(index, self.pack.content(self.train_rows + self.held), self.device, self.s.seed)
            if self.s.zipped:
                pth, index = self._pack(pth, index), None
            result.update(voice_pth=pth, voice_index=index, voice_step=step)
            self.report.progress("finish", 1, 1)
        result.update(
            steps_done=self.step, steps_planned=self.s.steps, improved=None, score=self.last_eval.get("best_score"), card=self.card["name"],
            precision=self.precision, seconds=round(time.perf_counter() - self.started, 1), stage_seconds=self.times,
            ms_per_step=round(1000.0 * self.times.get("train", 0) / self.run_steps, 1) if self.run_steps else None,
            peak_memory_mb=getattr(self, "train_peak", 0), can_resume=status == "stopped" and os.path.isfile(self.checkpoint),
        )
        self.control.clear()
        return result
