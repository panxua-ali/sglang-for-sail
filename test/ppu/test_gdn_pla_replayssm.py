"""PPU GDN ReplaySSM verify/commit PLA vs Triton parity and CUDA Graph tests.

CUDA_VISIBLE_DEVICES=0 SGLANG_SAIL_PLA_CUDA=1 \
    python -m pytest -q test/ppu/test_gdn_pla_replayssm.py

Requires a PPU PLA build containing pla.decode.gdn_replayssm_sglang (PR #88).
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_after_verify,
    gdn_replayssm_spec_decode,
)
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail

pytestmark = pytest.mark.skipif(not is_sail(), reason="requires PPU")


def _make_bundle(
    *,
    B=4,
    H=2,
    HV=8,
    K=128,
    V=128,
    T=4,
    L=16,
    layers=2,
    state_dtype=torch.float32,
    bias_dtype=torch.bfloat16,
):
    torch.manual_seed(20261203)
    device = torch.device("cuda")
    tokens = B * T
    slots = 2 * B + 2
    replay_slots = B + 4
    packed = (torch.randn(tokens, 2 * H * K + HV * V, device=device) * 0.2).to(
        torch.bfloat16
    )
    q_raw, k_raw, v_raw = torch.split(packed, [H * K, H * K, HV * V], dim=-1)
    q = q_raw.reshape(tokens, H, K)
    k = k_raw.reshape(tokens, H, K)
    v = v_raw.reshape(tokens, HV, V)
    a = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)
    b = (torch.randn(tokens, HV, device=device) * 0.2).to(torch.bfloat16)
    a_log = (torch.randn(HV, device=device) * 0.1).to(bias_dtype)
    dt_bias = (torch.randn(HV, device=device) * 0.1).to(bias_dtype)

    temporal = (torch.randn(layers, slots, HV, V, K, device=device) * 0.05).to(
        state_dtype
    )
    d_cache = (torch.randn(layers, replay_slots, HV, L, V, device=device) * 0.05).to(
        torch.bfloat16
    )
    k_cache = (torch.randn(layers, replay_slots, H, L, K, device=device) * 0.05).to(
        torch.bfloat16
    )
    g_cache = -torch.rand(
        layers, replay_slots, HV, L, device=device, dtype=torch.float32
    )
    has_residual = state_dtype != torch.float32
    rawv = (
        torch.zeros(layers, replay_slots, HV, L, V, device=device, dtype=torch.bfloat16)
        if has_residual
        else None
    )
    rawk = (
        torch.zeros(layers, replay_slots, H, L, K, device=device, dtype=torch.bfloat16)
        if has_residual
        else None
    )

    conv_dim, conv_w = 2 * H * K + HV * V, 3
    conv_backing = torch.arange(
        layers * (B + 1) * conv_dim * (T + conv_w - 1),
        device=device,
        dtype=torch.bfloat16,
    ).reshape(layers, B + 1, conv_dim, T + conv_w - 1)
    conv_window = conv_backing.as_strided(
        (layers, B + 1, T, conv_dim, conv_w),
        (conv_backing.stride(0), conv_backing.stride(1), 1, conv_backing.stride(2), 1),
    )
    conv_pool = torch.zeros(
        layers, slots, conv_dim, conv_w, device=device, dtype=torch.bfloat16
    )

    state_indices = torch.tensor(
        [i + 1 if i != 1 else -1 for i in range(B)], device=device, dtype=torch.int32
    )
    replay_indices = torch.arange(B, device=device, dtype=torch.int32)
    track_indices = torch.tensor(
        [slots - 1 - i if i % 2 == 0 else -1 for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    track_steps = torch.tensor(
        [0 if i % 2 == 0 else -1 for i in range(B)], device=device, dtype=torch.int32
    )
    accept_lens = torch.tensor(
        [min(T, i + 1) if i != 1 else 0 for i in range(B)],
        device=device,
        dtype=torch.int32,
    )
    last_steps = torch.where(accept_lens > 0, accept_lens - 1, -1).to(torch.int32)
    src_indices = torch.arange(B, device=device, dtype=torch.int32)
    write_pos = torch.zeros(replay_slots, device=device, dtype=torch.int32)
    cache_base = torch.zeros(replay_slots, device=device, dtype=torch.int32)
    is_flush = torch.zeros(replay_slots, device=device, dtype=torch.int8)
    query_start_loc = torch.arange(0, tokens + 1, T, device=device, dtype=torch.int32)

    spec_state = SimpleNamespace(
        temporal=temporal,
        replayssm_d=d_cache,
        replayssm_k=k_cache,
        replayssm_g=g_cache,
        replayssm_rawv=rawv,
        replayssm_rawk=rawk,
        conv=[conv_pool],
        intermediate_conv_window=[conv_window],
    )
    return dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        spec_state=spec_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        replay_indices=replay_indices,
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        accept_lens=accept_lens,
        last_steps=last_steps,
        track_indices=track_indices,
        track_steps=track_steps,
        src_indices=src_indices,
        L=L,
        T=T,
        layers=layers,
        fold_every_commit=has_residual,
    )


def _run_step(bundle):
    spec_state = bundle["spec_state"]
    outputs = []
    for layer_idx in range(bundle["layers"]):
        out = torch.empty_like(bundle["v"])
        gdn_replayssm_spec_decode(
            q=bundle["q"],
            k=bundle["k"],
            v=bundle["v"],
            a=bundle["a"],
            b=bundle["b"],
            A_log=bundle["A_log"],
            dt_bias=bundle["dt_bias"],
            checkpoint_state=spec_state.temporal[layer_idx],
            d_cache=spec_state.replayssm_d[layer_idx],
            k_cache=spec_state.replayssm_k[layer_idx],
            g_cache=spec_state.replayssm_g[layer_idx],
            rawv_cache=(
                None
                if spec_state.replayssm_rawv is None
                else spec_state.replayssm_rawv[layer_idx]
            ),
            rawk_cache=(
                None
                if spec_state.replayssm_rawk is None
                else spec_state.replayssm_rawk[layer_idx]
            ),
            beta_cache=None,
            out=out,
            query_start_loc=bundle["query_start_loc"],
            ssm_state_indices=bundle["state_indices"],
            replay_indices=bundle["replay_indices"],
            write_pos=bundle["write_pos"],
            cache_base=bundle["cache_base"],
            is_flush=bundle["is_flush"],
            max_cache_len=bundle["L"],
            max_spec_len=bundle["T"],
            null_block_id=-1,
            launch_mode="verify",
        )
        outputs.append(out)
    commit_gdn_replayssm_after_verify(
        spec_state=spec_state,
        write_pos=bundle["write_pos"],
        cache_base=bundle["cache_base"],
        is_flush=bundle["is_flush"],
        state_batch_indices=bundle["state_indices"],
        replay_indices=bundle["replay_indices"],
        accept_lens=bundle["accept_lens"],
        last_correct_step_indices=bundle["last_steps"],
        fold_every_commit=bundle["fold_every_commit"],
        max_spec_len=None if bundle["fold_every_commit"] else bundle["T"],
        mamba_track_indices=bundle["track_indices"],
        mamba_steps_to_track=bundle["track_steps"],
        src_indices_raw=bundle["src_indices"],
        null_block_id=-1,
    )
    torch.cuda.synchronize()
    return outputs


@pytest.mark.parametrize(
    "state_dtype,T,L",
    [
        (torch.float32, 3, 16),
        (torch.float32, 4, 16),
        (torch.bfloat16, 4, 16),
        (torch.bfloat16, 9, 16),
    ],
)
def test_pla_matches_triton_verify_and_after_verify(state_dtype, T, L):
    ref_bundle = _make_bundle(state_dtype=state_dtype, T=T, L=L)
    pla_bundle = copy.deepcopy(ref_bundle)

    with envs.SGLANG_SAIL_PLA_CUDA.override(False):
        ref_outs = _run_step(ref_bundle)
    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        pla_outs = _run_step(pla_bundle)

    atol = 3e-3 if state_dtype == torch.bfloat16 else 1.5e-3
    rtol = 1e-2 if state_dtype == torch.bfloat16 else 3e-3
    for ref_o, pla_o in zip(ref_outs, pla_outs):
        torch.testing.assert_close(pla_o, ref_o, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        pla_bundle["spec_state"].temporal,
        ref_bundle["spec_state"].temporal,
        atol=atol,
        rtol=rtol,
    )
    torch.testing.assert_close(
        pla_bundle["spec_state"].conv[0],
        ref_bundle["spec_state"].conv[0],
        atol=0.0,
        rtol=0.0,
    )
    for key in ("write_pos", "cache_base", "is_flush"):
        assert torch.equal(pla_bundle[key], ref_bundle[key]), key


def test_pla_verify_and_after_verify_cuda_graph_replay():
    bundle = _make_bundle(
        B=48, H=2, HV=8, T=4, L=16, layers=1, state_dtype=torch.float32
    )
    spec_state = bundle["spec_state"]
    saved_temporal = spec_state.temporal.clone()
    saved_d = spec_state.replayssm_d.clone()
    saved_k = spec_state.replayssm_k.clone()
    saved_g = spec_state.replayssm_g.clone()
    saved_conv = spec_state.conv[0].clone()
    out = torch.empty_like(bundle["v"])

    def reset():
        spec_state.temporal.copy_(saved_temporal)
        spec_state.replayssm_d.copy_(saved_d)
        spec_state.replayssm_k.copy_(saved_k)
        spec_state.replayssm_g.copy_(saved_g)
        spec_state.conv[0].copy_(saved_conv)
        bundle["write_pos"].zero_()
        bundle["cache_base"].zero_()
        bundle["is_flush"].zero_()
        out.fill_(17.0)

    def launch():
        gdn_replayssm_spec_decode(
            q=bundle["q"],
            k=bundle["k"],
            v=bundle["v"],
            a=bundle["a"],
            b=bundle["b"],
            A_log=bundle["A_log"],
            dt_bias=bundle["dt_bias"],
            checkpoint_state=spec_state.temporal[0],
            d_cache=spec_state.replayssm_d[0],
            k_cache=spec_state.replayssm_k[0],
            g_cache=spec_state.replayssm_g[0],
            rawv_cache=None,
            rawk_cache=None,
            beta_cache=None,
            out=out,
            query_start_loc=bundle["query_start_loc"],
            ssm_state_indices=bundle["state_indices"],
            replay_indices=bundle["replay_indices"],
            write_pos=bundle["write_pos"],
            cache_base=bundle["cache_base"],
            is_flush=bundle["is_flush"],
            max_cache_len=bundle["L"],
            max_spec_len=bundle["T"],
            null_block_id=-1,
            launch_mode="verify",
        )
        commit_gdn_replayssm_after_verify(
            spec_state=spec_state,
            write_pos=bundle["write_pos"],
            cache_base=bundle["cache_base"],
            is_flush=bundle["is_flush"],
            state_batch_indices=bundle["state_indices"],
            replay_indices=bundle["replay_indices"],
            accept_lens=bundle["accept_lens"],
            last_correct_step_indices=bundle["last_steps"],
            fold_every_commit=False,
            max_spec_len=bundle["T"],
            mamba_track_indices=bundle["track_indices"],
            mamba_steps_to_track=bundle["track_steps"],
            src_indices_raw=bundle["src_indices"],
            null_block_id=-1,
        )

    with envs.SGLANG_SAIL_PLA_CUDA.override(True):
        reset()
        launch()
        torch.cuda.synchronize()
        eager_out = out.clone()
        eager_temporal = spec_state.temporal.clone()
        eager_wp = bundle["write_pos"].clone()

        reset()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)

        for _ in range(2):
            reset()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager_out)
            assert torch.equal(spec_state.temporal, eager_temporal)
            assert torch.equal(bundle["write_pos"], eager_wp)
