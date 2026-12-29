"""One training step, recorded once on the graphics card and replayed from then on."""

from __future__ import annotations

from typing import Callable, List, Sequence

import torch

from rvc_trainer.core.fused import kernels

METRICS = ("loss_g", "loss_d", "adv", "features", "mel", "kl", "norm_g", "norm_d", "skipped")
# cudnn picks its kernels on the first normal steps, recording before that fails
WARMUP_STEPS = 2
SCALE_START, SCALE_MAX, SCALE_GROW_EVERY = 2.0**7, 2.0**16, 500


class TrainStep:
    """Updates both networks and the running average, returns ``METRICS`` as one tensor still on the card."""

    def __init__(self, net_g, net_d, bank_g, bank_e, bank_d, optim_g, optim_d, spectral, precision: str, device: str,
                 use_graph: bool = True, quick: bool = True, note: Callable[[str], None] = print):
        self.net_g, self.net_d, self.bank_g, self.bank_d = net_g, net_d, bank_g, bank_d
        self.optim_g, self.optim_d, self.spectral = optim_g, optim_d, spectral
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
        self.scaled = precision == "fp16"
        self.use_graph, self.note = bool(use_graph) and self.cuda, note
        self.quick = kernels(self.device.index or 0) if precision == "fp16" and self.cuda and quick else None
        self.ema_params = [p.data for p in bank_e.leaves]
        # one loss scale per network, the discriminator overflows on its own schedule
        self.scales = {k: torch.tensor(SCALE_START if self.scaled else 1.0, device=self.device) for k in "gd"}
        self.growth = {k: torch.zeros((), dtype=torch.int32, device=self.device) for k in "gd"}
        self._recorded = self._signature = None
        self._seen = 0

    def __call__(self, batch: Sequence[torch.Tensor], lr_g: float, lr_d: float, ema_weight: float) -> torch.Tensor:
        """``batch`` is wave with context, phone, pitch, f0, lengths, piece starts and speaker."""
        inputs = [*batch, torch.tensor([lr_g, lr_d, ema_weight], dtype=torch.float32)]
        signature = tuple(tuple(t.shape) for t in inputs)
        if self.use_graph:
            if self._recorded is None and self._seen >= WARMUP_STEPS:
                self._record(inputs, signature)
            if self._recorded is not None and self._signature == signature:
                graph, static, out = self._recorded
                for dst, src in zip(static, inputs):
                    dst.copy_(src, non_blocking=True)
                graph.replay()
                return out.clone()
        self._seen += 1
        with self._tuned():
            return self._run([t.to(self.device, non_blocking=True) for t in inputs])

    def _tuned(self):
        """Lets cudnn try its ways to do each convolution, only here because every other length would be tuned on its own."""
        # before the RTX 30 series the winners take gigabytes more memory for a few ms
        tune = self.cuda and torch.cuda.get_device_capability(self.device)[0] >= 8
        return torch.backends.cudnn.flags(enabled=True, benchmark=tune, deterministic=False, allow_tf32=True)

    def state_dict(self) -> dict:
        return {k: [self.scales[k].item(), self.growth[k].item()] for k in "gd"}

    def load_state_dict(self, state: dict) -> None:
        for k in "gd":
            self.scales[k].fill_(state[k][0] if self.scaled else 1.0)
            self.growth[k].fill_(state[k][1])

    def _record(self, inputs, signature) -> None:
        static = [t.to(self.device).clone() for t in inputs]
        self._clear_grads()
        graph = torch.cuda.CUDAGraph()
        try:
            with self._tuned(), torch.cuda.graph(graph):
                out = self._run(static, recording=True)
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            self.use_graph = False
            self._clear_grads()
            self.note(f"could not record the training step ({exc}), going on without it")
            return
        self._recorded, self._signature = (graph, static, out), signature

    def _clear_grads(self) -> None:
        self.optim_g.zero_grad(set_to_none=True)
        self.optim_d.zero_grad(set_to_none=True)

    def _amp(self, recording: bool):
        return torch.amp.autocast(self.device.type, dtype=self.dtype or torch.float16,
                                  enabled=self.cuda and self.dtype is not None, cache_enabled=not recording)

    def _update(self, key: str, optim, params: List[torch.Tensor], lr: torch.Tensor):
        """Unscales and steps, a step with broken gradients is skipped without asking the card about it."""
        grads = [p.grad for p in params if p.grad is not None]
        # one broken value makes the whole norm broken, the optimizer takes the scale out itself
        norm = torch.nn.utils.get_total_norm(grads) / self.scales[key]
        bad = (~norm.isfinite()).float()
        group = optim.param_groups[0]
        saved = group["lr"], group["capturable"]
        try:
            group["lr"], group["capturable"], optim.found_inf = lr, True, bad
            optim.grad_scale = self.scales[key]
            optim.step()
        finally:
            group["lr"], group["capturable"] = saved
            del optim.found_inf, optim.grad_scale
        if self.scaled:
            torch._amp_update_scale_(self.scales[key], self.growth[key], bad, 2.0, 0.5, SCALE_GROW_EVERY)
            self.scales[key].clamp_(1.0, SCALE_MAX)
        return norm, bad

    def _run(self, inputs, recording: bool = False) -> torch.Tensor:
        wave, phone, pitch, f0, lengths, starts, sid, scal = inputs
        net, hop, pad = self.net_g, self.net_g.hop, self.spectral.pad
        self._clear_grads()
        spec = self.spectral.spec(wave)
        mask = (torch.arange(spec.shape[-1], device=wave.device)[None] < lengths[:, None])[:, None, None].to(torch.float32)
        at = pad + starts[:, None] * hop + torch.arange(net.segment * hop, device=wave.device)
        real = wave.gather(1, at)
        with self._amp(recording):
            self.bank_g.spread(self.quick)
            made, (z_p, logs_q, m_p, logs_p) = net(phone, pitch, f0, (spec[:, :, None] * mask).contiguous(memory_format=torch.channels_last), mask, starts, sid)
            self.bank_g.clear()
        m_p, logs_p = m_p.float(), logs_p.float()
        kl = logs_p - logs_q - 0.5 + 0.5 * (z_p.float() - m_p).square() * torch.exp(-2.0 * logs_p)
        kl = (kl * mask).sum() / mask.sum()

        # the losses run against a detached copy, every judge frees its memory before the next one starts
        y = made.detach().float().requires_grad_(True)
        half = y.shape[0]
        loss_d = adv = feat = torch.zeros((), device=wave.device)
        with self._amp(recording):
            self.bank_d.spread(self.quick)
        blocks, grads = [], []
        for disc in self.net_d.discriminators:
            layers = [*disc.convs, disc.conv_post]
            own = []
            for m in layers:
                # the kernels look after the bias of every layer but the last
                for name in ("ready_weight",) if m.quick and m is not disc.conv_post else ("ready_weight", "ready_bias"):
                    blocks.append(getattr(m, name))
                    own.append(blocks[-1].detach().requires_grad_(True))
                    setattr(m, name, own[-1])
            folded = disc.fold(y)
            with self._amp(recording):
                heard = torch.cat([folded.detach(), disc.fold(real)]).to(own[0].dtype)
                maps = disc.maps(heard)
            said = maps[-1].float()
            part = (1.0 - said[half:]).square().mean() + said[:half].square().mean()
            grads += torch.autograd.grad(part * self.scales["d"], own)
            pull, fooled, off = disc.pull(heard, maps, half, self.scales["g"])
            folded.backward(pull.to(folded.dtype))
            loss_d, adv, feat = loss_d + part.detach(), adv + fooled, feat + off
            del maps, heard, said, part
        self.bank_d.clear()
        torch.autograd.backward(blocks, grads)
        norm_d, bad_d = self._update("d", self.optim_d, self.bank_d.leaves, scal[1])

        with torch.no_grad():
            goal = self.spectral.mel(real)
        mel = 45.0 * (goal - self.spectral.mel(y)).abs().mean()
        torch.autograd.backward(mel * self.scales["g"], inputs=[y])
        torch.autograd.backward([made, kl * self.scales["g"]], [y.grad.to(made.dtype), None])
        norm_g, bad_g = self._update("g", self.optim_g, self.bank_g.leaves, scal[0])
        if self.ema_params:
            with torch.no_grad():
                pairs = list(zip(self.ema_params, self.bank_g.leaves))
                big = [p for p in pairs if self.quick and p[0].numel() > 1 << 18]
                for slow, now in big:
                    self.quick.follow(slow, now, scal[2])
                slow, now = zip(*(p for p in pairs if not self.quick or p[0].numel() <= 1 << 18))
                gap = torch._foreach_sub(now, slow)
                torch._foreach_mul_(gap, scal[2])
                torch._foreach_add_(slow, gap)
        values = (adv + feat + mel + kl, loss_d, adv, feat, mel, kl, norm_g, norm_d, torch.maximum(bad_g, bad_d))
        return torch.stack([v.detach().float() for v in values])
