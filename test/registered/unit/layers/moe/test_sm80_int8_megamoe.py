import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import mega_moe_hook
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import mega_moe_sm80
from sglang.srt.layers.quantization import mixed_precision_w4
from sglang.srt.layers.quantization.mixed_precision_w4 import MixedPrecisionW4Config
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM80INT8MegaMoE(CustomTestCase):
    def test_startup_validates_eager_decode_capacity(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="auto",
            quantization="w8a8_int8",
            disaggregation_mode="decode",
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=32)),
            max_running_requests=128,
            attn_dp_size=1,
            tp_size=1,
            speculative_algorithm=None,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", architectures=["DeepseekV4ForCausalLM"]
            ),
            quantization="w8a8_int8",
            is_fp4_experts=False,
            hf_quant_config={},
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80, is_hip=False),
            ),
            patch.object(mega_moe_hook, "model_config_of", return_value=model_config),
            patch.object(mega_moe_sm80, "require_sm80_int8_mega_moe_apis"),
            mega_moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                64
            ),
        ):
            with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = 64
            mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.speculative_algorithm = "EAGLE"
            cfg.speculative_num_draft_tokens = 2
            cfg.speculative_eagle_topk = 4
            with self.assertRaisesRegex(ValueError, "required_per_rank=256"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.load_format = "remote_instance"
            with self.assertRaisesRegex(ValueError, "remote instance loading"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)

    def test_checkpoint_experts_are_validated_before_loading_and_packing(self):
        prefix = "model.layers.0.mlp.experts"
        params = {}
        for suffix in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            param = torch.nn.Parameter(torch.empty(1), requires_grad=False)
            param.weight_loader = Mock()
            params[f"{prefix}.{suffix}"] = param
        model = SimpleNamespace(
            model=SimpleNamespace(start_layer=0, end_layer=1, layers=[]),
            config=SimpleNamespace(
                n_routed_experts=1,
                num_hidden_layers=1,
                model_type="deepseek_v41",
                moe_intermediate_size=4,
                hidden_size=8,
            ),
            num_fused_shared_experts=0,
            num_layers=1,
            vision=None,
            wo_a_fp8=True,
            use_npu_arch35_mxfp8_wo_a=False,
            quant_config=W8A8Int8Config({}),
            named_parameters=params.items,
            remap_weight_name_to_dpsk_hf_format=lambda name, **kwargs: name,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            post_load_weights=Mock(),
            _prewarm_mhc_kernels=Mock(),
        )
        weights = []
        for projection, shape in (
            ("gate_proj", (4, 8)),
            ("up_proj", (4, 8)),
            ("down_proj", (8, 4)),
        ):
            name = f"{prefix}.0.{projection}"
            weights.append((f"{name}.weight", torch.zeros(shape, dtype=torch.int8)))
            weights.append((f"{name}.weight_scale", torch.ones(shape[0])))
        with (
            patch.object(deepseek_v4, "_is_sail", True),
            patch.object(deepseek_v4, "get_device_sm", return_value=80),
            patch.object(deepseek_v4, "get_moe_a2a_backend") as backend,
        ):
            backend.return_value.is_megamoe.return_value = True
            name, tensor = weights[0]
            with self.assertRaisesRegex(ValueError, "INT8 weight"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [(name, tensor.to(torch.bfloat16)), *weights[1:]]
                )
            params[f"{prefix}.w13_weight"].weight_loader.assert_not_called()
            with self.assertRaisesRegex(ValueError, "floating-point channel scale"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [weights[0], (weights[1][0], torch.ones(1)), *weights[2:]]
                )
            with self.assertRaisesRegex(ValueError, "missing expert shards"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights[:-1])
            model.post_load_weights.assert_not_called()
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights)
        model.post_load_weights.assert_called_once()
        self.assertTrue(params[f"{prefix}.w13_weight"]._sm80_int8_checkpoint_validated)
        scale_call = params[f"{prefix}.w2_weight_scale"].weight_loader.call_args
        self.assertEqual(scale_call.args[1].shape, (8, 1))

    def test_packing_declares_export_and_online_update_guards(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight"):
            setattr(
                experts, name, torch.nn.Parameter(torch.zeros(1, requires_grad=False))
            )
            setattr(experts, f"{name}_scale", torch.nn.Parameter(torch.ones(1, 1)))
        transform = Mock(side_effect=lambda l1, l2: (l1, l2))
        with patch.dict(
            "sys.modules",
            {"deep_gemm": SimpleNamespace(transform_weights_for_mega_moe=transform)},
        ):
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
        transform.assert_called_once()
        self.assertIn("cannot be exported", experts._weight_export_error)
        self.assertIn("Online weight updates", experts._derived_weight_cache_error)

    def test_shared_expert_fusion_respects_projection_precision(self):
        prefix = "model.layers.0.mlp.shared_experts"
        self.assertTrue(W8A8Int8Config({}).can_fuse_shared_expert_at(prefix))
        for ignored in (f"{prefix}.gate_proj", r"re:.*\.shared_experts\.down_proj$"):
            with self.subTest(ignored=ignored):
                config = W8A8Int8Config({"ignore": [ignored]})
                self.assertFalse(config.can_fuse_shared_expert_at(prefix))


class TestDeepseekV4MixedPrecisionW4Scales(CustomTestCase):
    @staticmethod
    def make_model(params, quant_config):
        return SimpleNamespace(
            model=SimpleNamespace(start_layer=0, end_layer=2, layers=[]),
            config=SimpleNamespace(n_routed_experts=1, num_hidden_layers=2),
            num_fused_shared_experts=0,
            num_layers=2,
            vision=None,
            wo_a_fp8=True,
            use_npu_arch35_mxfp8_wo_a=False,
            quant_config=quant_config,
            named_parameters=params.items,
            remap_weight_name_to_dpsk_hf_format=(
                deepseek_v4.DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format
            ),
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            post_load_weights=Mock(),
            _prewarm_mhc_kernels=Mock(),
        )

    def load(self, params, quant_config, weights, fused=True):
        with (
            patch.object(deepseek_v4, "_is_sail", True),
            patch.object(deepseek_v4, "get_device_sm", return_value=80),
            deepseek_v4.envs.SGLANG_OPT_FUSE_WQA_WKV.override(fused),
        ):
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                self.make_model(params, quant_config), weights
            )

    def check_dense_scales(self, fused, kv_first, q_suffix, kv_suffix):
        prefix = "model.layers.0.self_attn"
        config = MixedPrecisionW4Config(
            is_checkpoint_int8_serialized=True,
            weight_block_size=[4, 4],
            int8_channelwise_layers=[
                f"{prefix}.{projection}"
                for projection in ("wq_a", "wkv", "wo_a", "wo_b")
            ],
            packed_modules_mapping={"wqkv_a": ["wq_a", "wkv"]},
        )
        params, weights, expected = {}, [], {}
        for layer_id in (0, 1):
            prefix = f"model.layers.{layer_id}.self_attn"
            projections = (
                ("wqkv_a", "wo_a", "wo_b")
                if fused
                else ("wq_a", "wkv", "wo_a", "wo_b")
            )
            for projection in projections:
                sizes = (
                    [4, 4]
                    if projection == "wqkv_a"
                    else [4 if projection in ("wq_a", "wkv") else 8]
                )
                layer = LinearBase(
                    8, sum(sizes), quant_config=config, prefix=f"{prefix}.{projection}"
                )
                layer.quant_method.create_weights(
                    layer,
                    8,
                    sizes,
                    8,
                    sum(sizes),
                    torch.bfloat16,
                    weight_loader=deepseek_v4.default_weight_loader,
                )
                for name, param in layer.named_parameters():
                    param.data.fill_(-7)
                    params[f"{prefix}.{projection}.{name}"] = param
            shards = {}
            for index, projection in enumerate(("wq_a", "wkv", "wo_a", "wo_b")):
                rows = 4 if projection in ("wq_a", "wkv") else 8
                shape = (rows, 1) if layer_id == 0 else (rows // 4, 2)
                scale = torch.arange(shape[0] * shape[1], dtype=torch.float32)
                scale = scale.reshape(shape) + 2 + index * 8 + layer_id * 32
                weight = torch.full((rows, 8), index + 2, dtype=torch.int8)
                suffix = "weight_scale" if layer_id == 0 else "weight_scale_inv"
                checkpoint_suffix = (
                    "scale"
                    if layer_id
                    else (q_suffix if projection == "wq_a" else kv_suffix)
                )
                raw = f"layers.{layer_id}.attn.{projection}"
                shards[projection] = [
                    (f"{raw}.weight", weight),
                    (f"{raw}.{checkpoint_suffix}", scale),
                ]
                target = (
                    "wqkv_a"
                    if fused and projection in ("wq_a", "wkv")
                    else projection
                )
                for name, tensor in (("weight", weight), (suffix, scale)):
                    key = f"{prefix}.{target}.{name}"
                    expected[key] = (
                        torch.cat([expected[key], tensor])
                        if key in expected
                        else tensor
                    )
            order = (
                ("wkv", "wq_a", "wo_a", "wo_b")
                if kv_first
                else ("wq_a", "wkv", "wo_a", "wo_b")
            )
            weights.extend(
                entry for projection in order for entry in shards[projection]
            )
        self.load(params, config, weights, fused)
        for name, tensor in expected.items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(params[name], tensor, rtol=0, atol=0)

    def test_fused_channel_scales_and_block_scales_load(self):
        """Channel QKV scales must load without renaming blockwise scale targets."""
        for kv_first in (False, True):
            for suffixes in (("scale", "scale"), ("weight_scale_inv", "weight_scale")):
                with self.subTest(kv_first=kv_first, suffixes=suffixes):
                    self.check_dense_scales(True, kv_first, *suffixes)

    def test_unfused_channel_scales_and_block_scales_load(self):
        """Unfused channel scales must load rather than be skipped as absent."""
        self.check_dense_scales(False, True, "weight_scale_inv", "scale")

    def test_expert_scales_replace_initial_values(self):
        """Packed INT4 experts must load checkpoint scales instead of retaining ones."""
        config = MixedPrecisionW4Config(is_checkpoint_int8_serialized=True)
        experts = deepseek_v4.FusedMoE.__new__(deepseek_v4.FusedMoE)
        torch.nn.Module.__init__(experts)
        experts.quant_config = config
        with patch.object(mixed_precision_w4, "is_sail", return_value=True):
            experts.quant_method = mixed_precision_w4.W4AInt8MoEMethod(config)
        experts.uses_expert_location = False
        experts._expert_storage_rank = 0
        experts._num_local_routed = 1
        experts._has_fused_shared = False
        experts.moe_tp_size = 1
        experts.moe_tp_rank = 0
        experts.use_flashinfer_trtllm_moe = False
        experts.use_presharded_weights = False
        experts.moe_runner_config = SimpleNamespace(is_gated=True)
        experts.quant_method.create_weights(
            experts, 1, 8, 4, torch.bfloat16, weight_loader=experts.weight_loader
        )
        prefix = "model.layers.0.mlp.experts"
        params = {
            f"{prefix}.{name}": param
            for name, param in experts.named_parameters()
            if name.endswith("weight_scale")
        }
        gate = torch.arange(4, dtype=torch.float32).reshape(4, 1) + 2
        up = gate + 8
        down = torch.arange(8, dtype=torch.float32).reshape(8, 1) + 18
        self.load(
            params,
            config,
            [
                ("layers.0.ffn.experts.0.w3.scale", up),
                ("layers.0.ffn.experts.0.w1.weight_scale_inv", gate),
                ("layers.0.ffn.experts.0.w2.scale", down),
            ],
        )
        torch.testing.assert_close(experts.w13_weight_scale[0], torch.cat([gate, up]))
        torch.testing.assert_close(experts.w2_weight_scale[0], down)

    def test_missing_fused_scale_target_still_raises(self):
        """An absent fused scale must fail rather than drop both checkpoint shards."""
        config = MixedPrecisionW4Config(is_checkpoint_int8_serialized=True)
        scale = torch.ones(4, 1)
        with self.assertRaisesRegex(KeyError, "wqkv_a.weight_scale_inv"):
            self.load(
                {},
                config,
                [
                    ("layers.0.attn.wq_a.weight_scale_inv", scale),
                    ("layers.0.attn.wkv.weight_scale_inv", scale),
                ],
            )


if __name__ == "__main__":
    unittest.main()
