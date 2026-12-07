"""End-to-end tests for native ModelOpt NVFP4/FP8 loading and hybrid quantization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from engine.agent_api import inspect_capabilities, load_engine, memory_preflight
from engine.config import ModelConfig
from engine.layers.moe import EXPERT_STACK_KEY
from engine.model import DecoderModel
from engine.quant import (
    dequant_fp8,
    dequant_nvfp4,
    maybe_dequant_state,
    pack_modelopt_fp8,
    pack_modelopt_nvfp4,
)
from engine.qweight import QuantWeight, concat_quant_weights, quantize
from engine.synth import invert_engine_to_hf, random_engine_weights, write_config, write_hf_folder
from engine.weights import checkpoint_profile, load_weights

_NEMOTRON_HYBRID = {
    "architectures": ["NemotronHForCausalLM"],
    "model_type": "nemotron_h",
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "layer_norm_epsilon": 1e-5,
    "max_position_embeddings": 64,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "hybrid_override_pattern": "M*E",
    "mamba_num_heads": 4,
    "mamba_head_dim": 16,
    "ssm_state_size": 16,
    "n_groups": 2,
    "conv_kernel": 4,
    "chunk_size": 8,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "moe_shared_expert_intermediate_size": 64,
    "moe_latent_size": 64,
    "routed_scaling_factor": 2.5,
    "mlp_hidden_act": "relu2",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
}


def test_modelopt_nvfp4_scale2_dequant_matches_quantweight() -> None:
    """weight_scale (FP8 E4M3) * weight_scale_2 (FP32) must match QuantWeight exactly."""
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.03
    packed, fp8_scale, scale_2 = pack_modelopt_nvfp4(w, group_size=16)
    assert packed.dtype == torch.uint8 and packed.shape == (32, 32)
    assert fp8_scale.dtype == torch.float8_e4m3fn and fp8_scale.shape == (32, 4)
    assert scale_2.dtype == torch.float32 and scale_2.ndim == 0

    direct = dequant_nvfp4(packed, fp8_scale, (32, 64), group_size=16, scale_2=scale_2)
    via_state = maybe_dequant_state(
        {
            "x.weight": packed,
            "x.weight_scale": fp8_scale,
            "x.weight_scale_2": scale_2,
            "x.input_scale": torch.tensor(0.5, dtype=torch.float32),
        }
    )["x.weight"]
    qw = quantize(w, "nvfp4", group_size=16)
    torch.testing.assert_close(direct, qw.dequantize(out_dtype=torch.float32))
    torch.testing.assert_close(via_state, qw.dequantize(out_dtype=torch.float32))


def test_dequant_fp8_supports_scalar_per_row_and_2d_block_scales() -> None:
    torch.manual_seed(1)
    w = torch.randn(16, 32, dtype=torch.float32) * 0.2
    codes, s_scalar = pack_modelopt_fp8(w)
    rec = dequant_fp8(codes, s_scalar)
    assert (rec - w).norm() / w.norm() < 0.06

    # Per-row scale [N, 1]
    row_scale = torch.linspace(0.5, 2.0, 16).view(16, 1)
    torch.testing.assert_close(
        dequant_fp8(codes, row_scale),
        dequant_fp8(codes, None) * row_scale,
    )

    # 2D block scale [2, 4] over [16, 32]
    block_scale = torch.linspace(0.5, 1.5, 8).view(2, 4)
    want = dequant_fp8(codes, None) * block_scale.repeat_interleave(8, dim=0).repeat_interleave(
        8, dim=1
    )
    torch.testing.assert_close(dequant_fp8(codes, block_scale), want)


def test_concat_quant_weights_fp8_preserves_per_expert_global_scales() -> None:
    torch.manual_seed(2)
    parts = []
    for scale in (0.01, 0.5, 10.0):
        w = torch.randn(8, 64, dtype=torch.bfloat16) * scale
        codes, gs = pack_modelopt_fp8(w)
        parts.append(
            QuantWeight(
                kind="fp8",
                qweight=codes.view(torch.uint8).contiguous(),
                scales=None,
                zeros=None,
                channel_scale=None,
                global_scale=float(gs.item()),
                out_features=8,
                in_features=64,
                group_size=64,
                compute_dtype=torch.bfloat16,
            )
        )
    want = torch.cat([p.dequantize(out_dtype=torch.float32) for p in parts], dim=0)
    joined = concat_quant_weights(parts)
    assert joined.channel_scale is not None
    assert joined.experts == 3 and joined.expert_cols == 8
    torch.testing.assert_close(joined.dequantize(out_dtype=torch.float32), want)


def _write_native_nemotron_nvfp4_sharded(folder: Path, seed: int = 7) -> ModelConfig:
    """Build a 2-shard mixed NVFP4 + FP8 + BF16 Nemotron-H folder with a cross-shard split."""
    write_config(folder, _NEMOTRON_HYBRID)
    # Like NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4, advertise NVFP4 via hf_quant_config.json only.
    (folder / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.29.0"},
                "quantization": {"quant_algo": "NVFP4", "group_size": 16},
            }
        )
    )
    cfg = ModelConfig.from_pretrained(folder)
    engine_w = random_engine_weights(cfg, seed=seed)
    # Use small realistic weight scales so BF16/NVFP4/FP8 stay well-conditioned.
    for k, v in list(engine_w.items()):
        if k.endswith(("e_score_correction_bias", "moe.gate.weight", ".A_log", ".dt_bias", ".D")):
            engine_w[k] = (v * 0.05).float() if v.dim() >= 2 else v.float()
        elif v.dim() >= 2 and "norm" not in k:
            engine_w[k] = (v * 0.05).to(torch.bfloat16)
        else:
            engine_w[k] = v.to(torch.bfloat16)

    inv = invert_engine_to_hf(cfg)
    # Use real Nemotron-3-Super fc1/fc2 latent names.
    inv["layers.2.moe.latent_down.weight"] = "backbone.layers.2.mixer.fc1_latent_proj.weight"
    inv["layers.2.moe.latent_up.weight"] = "backbone.layers.2.mixer.fc2_latent_proj.weight"

    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}

    for eng_name, tensor in engine_w.items():
        hf_name = inv[eng_name]
        base = hf_name[: -len(".weight")] if hf_name.endswith(".weight") else hf_name
        # Mix NVFP4 (Mamba in_proj, MoE routed & shared experts), FP8 (Mamba out_proj, latent_down),
        # and BF16 (attention, norms, embed, lm_head, latent_up).
        if eng_name in {
            "layers.0.mamba.in_proj.weight",
            "layers.2.moe.shared.up.weight",
            "layers.2.moe.shared.down.weight",
        } or ".moe.experts." in eng_name:
            packed, sc, sc2 = pack_modelopt_nvfp4(tensor, group_size=16)
            # Deliberately split expert 2's weight and scales across shard 1 and shard 2
            # (reproducing the exact cross-shard split in NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4).
            if eng_name == "layers.2.moe.experts.2.down.weight":
                shard1[hf_name] = packed
                shard2[f"{base}.weight_scale"] = sc
                shard2[f"{base}.weight_scale_2"] = sc2
                shard2[f"{base}.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
            else:
                target = shard1 if eng_name.startswith("layers.0.") else shard2
                target[hf_name] = packed
                target[f"{base}.weight_scale"] = sc
                target[f"{base}.weight_scale_2"] = sc2
                target[f"{base}.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
        elif eng_name in {
            "layers.0.mamba.out_proj.weight",
            "layers.2.moe.latent_down.weight",
        }:
            codes, sc = pack_modelopt_fp8(tensor)
            target = shard1 if eng_name.startswith("layers.0.") else shard2
            target[hf_name] = codes
            target[f"{base}.weight_scale"] = sc
            target[f"{base}.input_scale"] = torch.tensor(0.5, dtype=torch.float32)
        else:
            target = shard1 if eng_name.startswith(("embed", "layers.0.", "layers.1.")) else shard2
            target[hf_name] = tensor.contiguous()

    # Add KV-cache aux scales like Nemotron-3-Super.
    shard1["backbone.layers.1.mixer.k_proj.k_scale"] = torch.tensor(0.1, dtype=torch.float32)
    shard1["backbone.layers.1.mixer.v_proj.v_scale"] = torch.tensor(0.1, dtype=torch.float32)

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_file(shard1, str(folder / s1_name))
    save_file(shard2, str(folder / s2_name))
    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
    )
    return cfg


def test_native_nemotron_nvfp4_fp8_sharded_loads_packed_and_matches_dequant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native ModelOpt NVFP4 + FP8 + cross-shard scales load straight to QuantWeight."""
    # Unrelated folder name proves detection comes from hf_quant_config.json, not directory name.
    folder = tmp_path / "my_hybrid_checkpoint"
    cfg = _write_native_nemotron_nvfp4_sharded(folder)

    caps = inspect_capabilities(folder)
    assert caps.nvfp4 is True
    assert caps.can_run is True

    profile = checkpoint_profile(folder)
    assert profile["native_quant"] == 1
    preflight = memory_preflight(folder, device="cpu", dtype="bfloat16", quant=None)
    assert preflight["resident_gb"] == pytest.approx(profile["bytes"] / 1e9, rel=1e-6)

    # Load directly into packed QuantWeights (default path).
    eng = load_engine(folder, device="cpu", dtype="bfloat16")
    assert eng.quantization is not None
    assert eng.quantization["compression"] > 1.0
    assert eng.quantization["packed_fraction"] > 0.5
    assert isinstance(eng.model.weights["layers.0.mamba.in_proj.weight"], QuantWeight)
    assert eng.model.weights["layers.0.mamba.in_proj.weight"].kind == "nvfp4"
    assert isinstance(eng.model.weights["layers.0.mamba.out_proj.weight"], QuantWeight)
    assert eng.model.weights["layers.0.mamba.out_proj.weight"].kind == "fp8"
    assert isinstance(eng.model.weights["layers.2.moe.latent_down.weight"], QuantWeight)
    assert eng.model.weights["layers.2.moe.latent_down.weight"].kind == "fp8"
    assert isinstance(eng.model.weights["layers.2.moe.shared.up.weight"], QuantWeight)
    assert eng.model.weights["layers.2.moe.shared.up.weight"].kind == "nvfp4"
    # Routed experts (including the cross-shard split expert 2) stacked as one NVFP4 QuantWeight.
    moe_stack = eng.model.weights[EXPERT_STACK_KEY]["layers.2.moe"]
    assert isinstance(moe_stack["up"], QuantWeight) and moe_stack["up"].kind == "nvfp4"
    assert isinstance(moe_stack["down"], QuantWeight) and moe_stack["down"].kind == "nvfp4"
    assert moe_stack["down"].experts == 4 and moe_stack["down"].channel_scale is not None
    # FP32 SSM & router params preserved in FP32.
    assert eng.model.weights["layers.0.mamba.A_log"].dtype == torch.float32
    assert eng.model.weights["layers.2.moe.gate.weight"].dtype == torch.float32

    # Compare prefill + cached decode logits against the dequant-on-load reference.
    ids = torch.randint(0, cfg.vocab_size, (1, 6))
    logits_packed = eng.model.forward(ids).float()
    assert torch.isfinite(logits_packed).all()

    cache = eng.model.make_cache(batch_size=1, device="cpu", dtype=torch.bfloat16)
    pre = eng.model.forward(ids[:, :-1], cache=cache).float()
    step = eng.model.forward(ids[:, -1:], cache=cache).float()
    torch.testing.assert_close(
        torch.cat((pre, step), dim=1), logits_packed, atol=2e-2, rtol=2e-2
    )

    monkeypatch.setenv("INFER_DEQUANT_ON_LOAD", "1")
    dense_w = load_weights(folder, cfg, device="cpu", dtype="bfloat16")
    assert all(isinstance(v, torch.Tensor) for v in dense_w.values())
    logits_deq = DecoderModel(cfg, dense_w).forward(ids).float()
    torch.testing.assert_close(logits_packed, logits_deq, atol=5e-3, rtol=5e-3)


def test_runtime_nvfp4_packs_mamba_latent_and_gdn_projections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """INFER_QUANT=nvfp4 on BF16 hybrids must pack Mamba, LatentMoE, and GDN linears."""
    monkeypatch.setenv("INFER_QUANT_MIN_NUMEL", "1024")

    # 1. Nemotron-H BF16 -> NVFP4
    nem_dir = write_config(tmp_path / "nem_bf16", _NEMOTRON_HYBRID)
    nem_cfg = ModelConfig.from_pretrained(nem_dir)
    write_hf_folder(nem_dir, nem_cfg, random_engine_weights(nem_cfg, seed=11))
    nem_eng = load_engine(nem_dir, device="cpu", dtype="bfloat16", quant="nvfp4")
    for key in (
        "layers.0.mamba.in_proj.weight",
        "layers.0.mamba.out_proj.weight",
        "layers.2.moe.latent_down.weight",
        "layers.2.moe.latent_up.weight",
        "layers.2.moe.shared.up.weight",
        "layers.2.moe.shared.down.weight",
    ):
        assert isinstance(nem_eng.model.weights[key], QuantWeight), f"{key} was not packed"
    ids = torch.randint(0, nem_cfg.vocab_size, (1, 5))
    assert torch.isfinite(nem_eng.model.forward(ids)).all()

    # 2. Qwen3.5 GDN BF16 -> NVFP4
    gdn_raw = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5",
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "layer_types": ["linear_attention", "full_attention"],
        "attn_output_gate": True,
        "partial_rotary_factor": 0.5,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
    }
    gdn_dir = write_config(tmp_path / "qwen35_bf16", gdn_raw)
    gdn_cfg = ModelConfig.from_pretrained(gdn_dir)
    write_hf_folder(gdn_dir, gdn_cfg, random_engine_weights(gdn_cfg, seed=13))
    gdn_eng = load_engine(gdn_dir, device="cpu", dtype="bfloat16", quant="nvfp4")
    for key in (
        "layers.0.gdn.in_proj_qkv.weight",
        "layers.0.gdn.in_proj_z.weight",
        "layers.0.gdn.out_proj.weight",
    ):
        assert isinstance(gdn_eng.model.weights[key], QuantWeight), f"{key} was not packed"
    cache = gdn_eng.model.make_cache(batch_size=1, device="cpu", dtype=torch.bfloat16)
    gdn_ids = torch.randint(0, gdn_cfg.vocab_size, (1, 5))
    pre = gdn_eng.model.forward(gdn_ids[:, :4], cache=cache)
    step = gdn_eng.model.forward(gdn_ids[:, 4:], cache=cache)
    assert torch.isfinite(pre).all() and torch.isfinite(step).all()
