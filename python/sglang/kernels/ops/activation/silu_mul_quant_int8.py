"""Fused SiLU-and-mul + per-token INT8 quant (W4A8 MoE down-projection input).

Replaces the two-step sequence used by the w4a8/int8 MoE runner

    sgl_kernel.silu_and_mul(out1, out2_bf16)
    per_token_quant_int8(out2_bf16) -> (a_int8, a_scale)

with a single pass that reads the gate/up halves once and writes INT8 directly.
Only the contiguous (non-masked) layout is covered; the masked DeepGEMM paths
keep their own kernel.

Numerics are matched against the two-step reference:
    y     = bf16( silu(gate) * up )       # gate/up clamped when swiglu_limit is set
    amax  = max(|y|) floored at 1e-10
    q     = round(y * 127 / amax)         # int8
    scale = amax / 127                    # float32
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _silu_and_mul_quant_int8_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    stride_x,
    stride_o,
    N,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    gate = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + row * stride_x + N + cols, mask=mask, other=0.0).to(tl.float32)

    if LIMIT > 0.0:
        gate = tl.minimum(gate, LIMIT)
        up = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)

    y = gate / (1.0 + libdevice.exp(-gate)) * up
    # silu_and_mul writes bf16 before quantizing; keep the same rounding point.
    y = y.to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-10)
    q = libdevice.round(y * (127.0 / amax))

    tl.store(out_ptr + row * stride_o + cols, q.to(tl.int8), mask=mask)
    tl.store(scale_ptr + row, amax * (1.0 / 127.0))


def silu_and_mul_post_quant_int8(
    gateup: torch.Tensor,
    swiglu_limit: Optional[float] = None,
    scale_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused silu(gate)*up + per-token int8 quant for a contiguous [M, 2N] bf16 tensor."""
    assert gateup.is_contiguous(), "gateup must be contiguous"
    assert gateup.dtype == torch.bfloat16, f"gateup must be bf16, got {gateup.dtype}"
    assert gateup.dim() == 2 and gateup.shape[1] % 2 == 0

    M, N2 = gateup.shape
    N = N2 // 2
    out = torch.empty((M, N), device=gateup.device, dtype=torch.int8)
    scale = torch.empty((M, 1), device=gateup.device, dtype=scale_dtype)
    if M == 0 or N == 0:
        return out, scale

    BLOCK = triton.next_power_of_2(N)
    num_warps = min(max(BLOCK // 512, 1), 8)
    _silu_and_mul_quant_int8_kernel[(M,)](
        gateup,
        out,
        scale,
        gateup.stride(0),
        out.stride(0),
        N,
        LIMIT=float(swiglu_limit) if swiglu_limit is not None else 0.0,
        BLOCK=BLOCK,
        num_warps=num_warps,
        num_stages=1,
    )
    return out, scale
