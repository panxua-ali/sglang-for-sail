"""Numerical parity: fused silu_and_mul + per-token int8 quant vs the two-step path.

``silu_and_mul_post_quant_int8`` must reproduce

    sgl_kernel.silu_and_mul(gateup, out_bf16)
    per_token_quant_int8(out_bf16)

including the bf16 rounding point and the optional ``swiglu_limit`` clamp.
"""

import pytest
import torch
from sgl_kernel import silu_and_mul

from sglang.kernels.ops.activation.silu_mul_quant_int8 import (
    silu_and_mul_post_quant_int8,
)
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(not is_sail(), reason="PPU-only kernel")


def _reference(x, swiglu_limit=None):
    M, N2 = x.shape
    N = N2 // 2
    if swiglu_limit is not None:
        gate, up = x[:, :N], x[:, N:]
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        gate = gate.clamp(max=swiglu_limit)
        x = torch.cat([gate, up], dim=-1).contiguous()
    out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    silu_and_mul(x, out)
    return per_token_quant_int8(out)


def _check(M, N, scale=4.0, swiglu_limit=None):
    torch.manual_seed(1130)
    x = (torch.randn(M, 2 * N, device="cuda", dtype=torch.float32) * scale).to(
        torch.bfloat16
    )
    q_ref, s_ref = _reference(x, swiglu_limit)
    q, s = silu_and_mul_post_quant_int8(x, swiglu_limit=swiglu_limit)

    assert q.shape == q_ref.shape, (q.shape, q_ref.shape)
    assert q.dtype == q_ref.dtype and s.dtype == s_ref.dtype
    diff = (q.to(torch.int32) - q_ref.to(torch.int32)).abs()
    exact = (diff == 0).float().mean().item()
    max_diff = diff.max().item()
    s_err = (s.float() - s_ref.float()).abs().max().item()
    print(
        f"M={M:<5} N={N:<5} limit={swiglu_limit} exact={exact * 100:.4f}% "
        f"max|dq|={max_diff} max|dscale|={s_err:.3e}"
    )
    assert max_diff <= 1, f"int8 mismatch {max_diff}"
    assert s_err <= 1e-6 * max(1.0, s_ref.float().abs().max().item())


def test_parity():
    for M, N in [(1, 128), (7, 1024), (128, 4096), (37, 8192), (512, 2048)]:
        _check(M, N)
        _check(M, N, swiglu_limit=10.0)


def test_empty_input():
    x = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    q, s = silu_and_mul_post_quant_int8(x)
    assert q.shape == (0, 128) and q.dtype == torch.int8
    assert s.shape == (0, 1) and s.dtype == torch.float32


if __name__ == "__main__":
    test_parity()
    test_empty_input()
    print("ok")
