"""One training step, recorded once on the graphics card and replayed from then on."""

from __future__ import annotations

from typing import Callable, List, Sequence

import torch

METRICS = ("loss_g", "loss_d", "adv", "features", "mel", "kl", "norm_g", "norm_d", "skipped")
# cudnn picks its kernels on the first normal steps, recording before that fails
WARMUP_STEPS = 2
SCALE_START, SCALE_MAX, SCALE_GROW_EVERY = 2.0**7, 2.0**16, 500


class TrainStep:
    """Updates both networks and the running average, returns ``METRICS`` as one tensor still on the card."""

    def __init__(self, net_g, ema_g, net_d, optim_g, optim_d, spectral, precision: str, device: str,
                 use_graph: bool = True, shared: bool = True, note: Callable[[str], None] = print):
        self.net_g, self.ema_g, self.net_d = net_g, ema_g, net_d
        self.optim_g, self.optim_d, self.spectral = optim_g, optim_d, spectral
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
        self.scaled = precision == "fp16"
        self.use_graph, self.shared, self.note = bool(use_graph) and self.cuda, shared, note
        self.g_params, self.d_params = list(net_g.parameters()), list(net_d.parameters())
        self.ema_params = list(ema_g.parameters()) if ema_g is not None else []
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
        return self._run([t.to(self.device, non_blocking=True) for t in inputs])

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
            with torch.cuda.graph(graph):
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
        bad = torch.zeros((), device=self.device)
        torch._amp_foreach_non_finite_check_and_unscale_(grads, bad, self.scales[key].reciprocal())
        norm = torch.nn.utils.get_total_norm(grads)
        group = optim.param_groups[0]
        saved = group["lr"], group["capturable"]
        try:
            group["lr"], group["capturable"], optim.found_inf = lr, True, bad
            optim.step()
        finally:
            group["lr"], group["capturable"] = saved
            del optim.found_inf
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
            made, (z_p, logs_q, m_p, logs_p) = net(phone, pitch, f0, (spec[:, :, None] * mask).contiguous(memory_format=torch.channels_last), mask, starts, sid)
        m_p, logs_p = m_p.float(), logs_p.float()
        kl = logs_p - logs_q - 0.5 + 0.5 * (z_p.float() - m_p).square() * torch.exp(-2.0 * logs_p)
        kl = (kl * mask).sum() / mask.sum()

        # the losses run against a detached copy, every piece frees its memory before the next one starts
        y = made.detach().float().requires_grad_(True)
        loss_d = adv = feat = torch.zeros((), device=wave.device)
        for disc in self.net_d.discriminators:
            params = list(disc.parameters())
            with self._amp(recording):
                weights = disc.weights()
                fake, seen = disc(y, weights), disc(real, weights)
            part = (1.0 - seen[-1].float()).square().mean() + fake[-1].float().square().mean()
            torch.autograd.backward(part * self.scales["d"], inputs=params, retain_graph=True)
            loss_d = loss_d + part.detach()
            gen = (1.0 - fake[-1].float()).square().mean()
            same = 2.0 * sum((a.detach() - b).abs().float().mean() for a, b in zip(seen, fake))
            torch.autograd.backward((gen + same) * self.scales["g"], inputs=[y])
            adv, feat = adv + gen.detach(), feat + same.detach()
        norm_d, bad_d = self._update("d", self.optim_d, self.d_params, scal[1])

        with torch.no_grad():
            goal = self.spectral.mel(real)
        mel = 45.0 * (goal - self.spectral.mel(y)).abs().mean()
        torch.autograd.backward(mel * self.scales["g"], inputs=[y])
        torch.autograd.backward([made, kl * self.scales["g"]], [y.grad.to(made.dtype), None])
        norm_g, bad_g = self._update("g", self.optim_g, self.g_params, scal[0])
        if self.ema_params:
            with torch.no_grad():
                gap = torch._foreach_sub(self.g_params, self.ema_params)
                torch._foreach_mul_(gap, scal[2])
                torch._foreach_add_(self.ema_params, gap)
        values = (adv + feat + mel + kl, loss_d, adv, feat, mel, kl, norm_g, norm_d, torch.maximum(bad_g, bad_d))
        return torch.stack([v.detach().float() for v in values])
