"""Small kernels that do in one trip through memory what takes several torch operations, for half precision sound with the channels last."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

SLOPE = 0.1
# rows a warp walks over, 8 warps with 32 channels each make a block
ROWS = 32
# the same for one sound of a batch, all of it has to fit in one block going back
CHUNK = 64

COMMON = """
typedef unsigned short u16;
static __device__ __forceinline__ float wide(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static __device__ __forceinline__ u16 slim(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#define EACH(rows, cols) \\
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (blockIdx.y * 8 + (threadIdx.x >> 5)) * ROWS; \\
    if (c >= cols) return; \\
    const int last = first + ROWS < rows ? first + ROWS : rows; \\
    for (int r = first; r < last; ++r)
"""

KERNELS = {
    "bend": """
__global__ void bend(u16 * y, const float * bias, int rows, int cols) {
    const float b = blockIdx.x * 32 + (threadIdx.x & 31) < cols ? bias[blockIdx.x * 32 + (threadIdx.x & 31)] : 0.0f;
    EACH(rows, cols) {
        const long long i = (long long) r * cols + c;
        const float v = wide(y[i]) + b;
        y[i] = slim(v > 0.0f ? v : v * SLOPE);
    }
}""",
    "bend_back": """
__global__ void bend_back(const u16 * g, const u16 * y, u16 * out, float * bias, int rows, int cols) {
    float sum = 0.0f;
    EACH(rows, cols) {
        const long long i = (long long) r * cols + c;
        const float v = wide(g[i]) * (wide(y[i]) > 0.0f ? 1.0f : SLOPE);
        out[i] = slim(v);
        sum += v;
    }
    if (first < rows) atomicAdd(&bias[c], sum);
}""",
    "hop": """
__global__ void hop(const u16 * x, u16 * y, const float * bias, u16 * bent, int rows, int cols) {
    const float b = blockIdx.x * 32 + (threadIdx.x & 31) < cols ? bias[blockIdx.x * 32 + (threadIdx.x & 31)] : 0.0f;
    EACH(rows, cols) {
        const long long i = (long long) r * cols + c;
        const float v = wide(x[i]) + wide(y[i]) + b;
        y[i] = slim(v);
        bent[i] = slim(v > 0.0f ? v : v * SLOPE);
    }
}""",
    "hop_back": """
__global__ void hop_back(const u16 * g, const u16 * gb, const u16 * bent, u16 * out, float * bias, int rows, int cols) {
    float sum = 0.0f;
    EACH(rows, cols) {
        const long long i = (long long) r * cols + c;
        const float v = wide(g[i]) + wide(gb[i]) * (wide(bent[i]) > 0.0f ? 1.0f : SLOPE);
        out[i] = slim(v);
        sum += v;
    }
    if (first < rows) atomicAdd(&bias[c], sum);
}""",
    "pull": """
__global__ void pull(const u16 * g, const u16 * made, const u16 * real, const float * scale, float * off, u16 * out, double one, int bent, int rows, int cols) {
    const float each = (float) one, push = each * scale[0];
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (blockIdx.y * 8 + (threadIdx.x >> 5)) * ROWS;
    const int last = first + ROWS < rows ? first + ROWS : rows;
    float sum = 0.0f;
    if (c < cols)
        for (int r = first; r < last; ++r) {
            const long long i = (long long) r * cols + c;
            const float m = wide(made[i]), gap = m - wide(real[i]);
            float v = wide(g[i]) + (gap > 0.0f ? push : gap < 0.0f ? -push : 0.0f);
            if (bent && !(m > 0.0f)) v *= SLOPE;
            out[i] = slim(v);
            sum += fabsf(gap);
        }
    for (int k = 16; k; k >>= 1) {
        float other;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=f"(other) : "f"(sum), "r"(k));
        sum += other;
    }
    if ((threadIdx.x & 31) == 0 && first < rows) atomicAdd(off, sum * each);
}""",
    "follow": """
__global__ void follow(float * slow, const float * now, const float * by, int size) {
    for (long long i = blockIdx.x * 256LL + threadIdx.x, n = 0; n < 16 && i < size; ++n, i += gridDim.x * 256LL) slow[i] += (now[i] - slow[i]) * by[0];
}""",
    "weigh": """
__global__ void weigh(const float * v, const float * g, u16 * out, int count, int in, int width) {
    __shared__ float part[256];
    const int t = threadIdx.x, size = in * width;
    const float * row = v + (long long) blockIdx.x * size;
    float sum = 0.0f;
    for (int i = t; i < in; i += 256)
        for (int k = 0; k < width; ++k) sum += row[i * width + k] * row[i * width + k];
    part[t] = sum;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (t < n) part[t] += part[t + n];
        __syncthreads();
    }
    const float by = g[blockIdx.x] / sqrtf(part[0]);
    u16 * to = out + (long long) blockIdx.x * size;
    for (int i = t; i < in; i += 256)
        for (int k = 0; k < width; ++k) to[k * in + i] = slim(row[i * width + k] * by);
}""",
    "weigh_back": """
__global__ void weigh_back(const u16 * d, const float * v, const float * g, float * dv, float * dg, int count, int in, int width) {
    __shared__ float part[256], both[256];
    const int t = threadIdx.x, size = in * width;
    const float * row = v + (long long) blockIdx.x * size;
    const u16 * from = d + (long long) blockIdx.x * size;
    float sum = 0.0f, dot = 0.0f;
    for (int i = t; i < in; i += 256)
        for (int k = 0; k < width; ++k) {
            const float x = row[i * width + k];
            sum += x * x;
            dot += x * wide(from[k * in + i]);
        }
    part[t] = sum;
    both[t] = dot;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (t < n) part[t] += part[t + n], both[t] += both[t + n];
        __syncthreads();
    }
    const float norm = sqrtf(part[0]), by = g[blockIdx.x] / norm, along = both[0] / part[0];
    if (t == 0) dg[blockIdx.x] = both[0] / norm;
    float * to = dv + (long long) blockIdx.x * size;
    for (int i = t; i < in; i += 256)
        for (int k = 0; k < width; ++k) to[i * width + k] = by * (wide(from[k * in + i]) - along * row[i * width + k]);
}""",
    "gate": """
__global__ void gate(u16 * y, const float * bias, const u16 * cond, u16 * out, int apart, int rows, int half) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (blockIdx.y * 8 + (threadIdx.x >> 5)) * CHUNK;
    if (c >= half) return;
    const int last = first + CHUNK < rows ? first + CHUNK : rows;
    const u16 * k = cond + (long long) blockIdx.z * apart;
    const float a = bias[c] + wide(k[c]), b = bias[c + half] + wide(k[c + half]);
    for (int r = first; r < last; ++r) {
        const long long i = (long long) blockIdx.z * rows + r;
        u16 * at = y + i * 2 * half + c;
        const float u = wide(at[0]) + a, w = wide(at[half]) + b;
        at[0] = slim(u);
        at[half] = slim(w);
        out[i * half + c] = slim(tanhf(u) / (1.0f + expf(-w)));
    }
}""",
    "gate_back": """
__global__ void gate_back(const u16 * g, const u16 * y, u16 * out, float * bias, u16 * cond, int rows, int half) {
    __shared__ float part[2][256];
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (threadIdx.x >> 5) * CHUNK;
    const int last = first + CHUNK < rows ? first + CHUNK : rows;
    float one = 0.0f, two = 0.0f;
    if (c < half)
        for (int r = first; r < last; ++r) {
            const long long i = (long long) blockIdx.z * rows + r;
            const float t = tanhf(wide(y[i * 2 * half + c])), s = 1.0f / (1.0f + expf(-wide(y[i * 2 * half + half + c]))), d = wide(g[i * half + c]);
            const float u = d * s * (1.0f - t * t), w = d * t * s * (1.0f - s);
            out[i * 2 * half + c] = slim(u);
            out[i * 2 * half + half + c] = slim(w);
            one += u;
            two += w;
        }
    part[0][threadIdx.x] = one;
    part[1][threadIdx.x] = two;
    __syncthreads();
    if (threadIdx.x >= 32 || c >= half) return;
    for (int k = 32; k < 256; k += 32) one += part[0][threadIdx.x + k], two += part[1][threadIdx.x + k];
    cond[blockIdx.z * 2 * half + c] = slim(one);
    cond[blockIdx.z * 2 * half + half + c] = slim(two);
    atomicAdd(&bias[c], one);
    atomicAdd(&bias[c + half], two);
}""",
    "merge": """
__global__ void merge(const float * x, const u16 * o, const float * bias, const float * mask, const u16 * total, float * nx, u16 * slimmer, u16 * nt, int started, int rows, int half) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (blockIdx.y * 8 + (threadIdx.x >> 5)) * ROWS;
    if (c >= half) return;
    const int last = first + ROWS < rows ? first + ROWS : rows;
    const float a = bias[c], b = bias[c + half];
    for (int r = first; r < last; ++r) {
        const long long i = (long long) r * half + c, j = (long long) r * 2 * half + c;
        const float v = (x[i] + wide(o[j]) + a) * mask[r], w = wide(o[j + half]) + b;
        nx[i] = v;
        slimmer[i] = slim(v);
        nt[i] = slim(started ? w + wide(total[i]) : w);
    }
}""",
    "merge_back": """
__global__ void merge_back(const float * g, const u16 * gs, const u16 * gt, const float * mask, float * dx, u16 * out, float * bias, int more, int rows, int half) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31), first = (blockIdx.y * 8 + (threadIdx.x >> 5)) * ROWS;
    if (c >= half) return;
    const int last = first + ROWS < rows ? first + ROWS : rows;
    float one = 0.0f, two = 0.0f;
    for (int r = first; r < last; ++r) {
        const long long i = (long long) r * half + c, j = (long long) r * 2 * half + c;
        const float v = ((more ? g[i] : 0.0f) + wide(gs[i])) * mask[r], w = wide(gt[i]);
        dx[i] = v;
        out[j] = slim(v);
        out[j + half] = gt[i];
        one += v;
        two += w;
    }
    if (first < rows) {
        atomicAdd(&bias[c], one);
        atomicAdd(&bias[c + half], two);
    }
}""",
}


class Kernels:
    def __init__(self):
        head = f"#define ROWS {ROWS}\n#define CHUNK {CHUNK}\n#define SLOPE {SLOPE}f\n{COMMON}"
        self.made = {name: torch.cuda._compile_kernel(head + text, name) for name, text in KERNELS.items()}

    def run(self, name: str, like: torch.Tensor, *args) -> None:
        cols = like.shape[1]
        rows = like.numel() // cols
        self.made[name](grid=((cols + 31) // 32, (rows + 8 * ROWS - 1) // (8 * ROWS), 1), block=(256, 1, 1), args=[*args, rows, cols])


    def weights(self, name: str, count: int, *args) -> None:
        self.made[name](grid=(count, 1, 1), block=(256, 1, 1), args=[*args])

    def follow(self, slow: torch.Tensor, now: torch.Tensor, by: torch.Tensor) -> None:
        self.made["follow"](grid=((now.numel() + 4095) // 4096, 1, 1), block=(256, 1, 1), args=[slow, now, by, now.numel()])

    def sounds(self, name: str, batch: int, rows: int, half: int, *args) -> None:
        self.made[name](grid=((half + 31) // 32, (rows + 8 * CHUNK - 1) // (8 * CHUNK), batch), block=(256, 1, 1), args=[*args, rows, half])


@lru_cache(maxsize=None)
def kernels(card: int) -> Optional[Kernels]:
    """None when this install or card cannot do it, everything has a plain path too."""
    try:
        with torch.cuda.device(card):
            return Kernels()
    except Exception:
        return None


def packed(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)


class Bend(torch.autograd.Function):
    """Adds the bias and applies leaky relu, in place. The gradient of the bias goes straight into ``total``."""

    @staticmethod
    def forward(ctx, y, bias, total, k):
        k.run("bend", y, y, bias)
        ctx.mark_dirty(y)
        ctx.save_for_backward(y)
        ctx.total, ctx.k = total, k
        return y

    @staticmethod
    def backward(ctx, g):
        (y,), g = ctx.saved_tensors, packed(g)
        out = torch.empty_like(y)
        ctx.k.run("bend_back", y, g, y, out, ctx.total)
        return out, None, None, None


class Hop(torch.autograd.Function):
    """x + y + bias, and the same after leaky relu."""

    @staticmethod
    def forward(ctx, x, y, bias, total, k):
        bent = torch.empty_like(y)
        k.run("hop", y, packed(x), y, bias, bent)
        ctx.mark_dirty(y)
        ctx.save_for_backward(bent)
        ctx.total, ctx.k = total, k
        return y, bent

    @staticmethod
    def backward(ctx, g, gb):
        (bent,) = ctx.saved_tensors
        out = torch.empty_like(bent)
        ctx.k.run("hop_back", bent, packed(g), packed(gb), bent, out, ctx.total)
        return out, out, None, None, None


class Weigh(torch.autograd.Function):
    """Weight norm along the first dimension, straight to half precision with the channels last."""

    @staticmethod
    def forward(ctx, v, g, k):
        shape = v.shape if v.dim() == 4 else (v.shape[0], v.shape[1], 1, v.shape[2])
        out = torch.empty(shape, dtype=torch.float16, device=v.device, memory_format=torch.channels_last)
        k.weights("weigh", v.shape[0], v, g, out, v.shape[0], v.shape[1], v.shape[2])
        ctx.save_for_backward(v, g)
        ctx.k = k
        return out

    @staticmethod
    def backward(ctx, d):
        v, g = ctx.saved_tensors
        dv, dg = torch.empty_like(v), torch.empty_like(g)
        ctx.k.weights("weigh_back", v.shape[0], packed(d), v, g, dv, dg, v.shape[0], v.shape[1], v.shape[2])
        return dv, dg, None


class Gate(torch.autograd.Function):
    """tanh of one half of the channels times sigmoid of the other, after adding the bias and what the speaker adds."""

    @staticmethod
    def forward(ctx, y, cond, bias, total, k):
        b, size, _, t = y.shape
        out = torch.empty((b, size // 2, 1, t), dtype=y.dtype, device=y.device, memory_format=torch.channels_last)
        k.sounds("gate", b, t, size // 2, y, bias, cond, out, cond.stride(0))
        ctx.mark_dirty(y)
        ctx.save_for_backward(y)
        ctx.total, ctx.k = total, k
        ctx.set_materialize_grads(False)
        return y, out

    @staticmethod
    def backward(ctx, _, g):
        (y,) = ctx.saved_tensors
        b, size, _, t = y.shape
        out, cond = torch.empty_like(y), torch.empty((b, size, 1, 1), dtype=y.dtype, device=y.device)
        ctx.k.sounds("gate_back", b, t, size // 2, packed(g), y, out, ctx.total, cond)
        return out, cond, None, None, None


class Merge(torch.autograd.Function):
    """Adds one half of the channels to the running sound and the other half to the sum of all layers."""

    @staticmethod
    def forward(ctx, x, o, total, mask, bias, sums, k):
        nx = torch.empty_like(x)
        out, nt = (torch.empty_like(x, dtype=o.dtype) for _ in range(2))
        k.run("merge", x, x, o, bias, mask, o if total is None else total, nx, out, nt, int(total is not None))
        ctx.save_for_backward(mask)
        ctx.sums, ctx.k, ctx.first = sums, k, total is None
        ctx.set_materialize_grads(False)
        return nx, out, nt

    @staticmethod
    def backward(ctx, g, gs, gt):
        (mask,) = ctx.saved_tensors
        b, size, _, t = gs.shape
        dx = torch.empty_like(gs, dtype=torch.float32)
        out = torch.empty((b, size * 2, 1, t), dtype=gs.dtype, device=gs.device, memory_format=torch.channels_last)
        ctx.k.run("merge_back", gs, packed(gs) if g is None else packed(g), packed(gs), packed(gt), mask, dx, out, ctx.sums, int(g is not None))
        return dx, out, None if ctx.first else gt, None, None, None, None
