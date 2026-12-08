"""Agent-facing plug-and-play API.

Agents pass a model directory (config.json + weights + tokenizer).
The engine reads config.json, auto-detects the recipe, and generates.

North star: Nemotron NVFP4 on DGX Spark — MTP lands with Super later.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch

from engine.config import ModelConfig
from engine.detect import (
    UnsupportedRecipeError,
    can_run as recipe_can_run,
    detect_missing,
    detect_quant_flags,
    detect_recipe_id,
    detect_vision_family,
)
from engine.generate import (
    generate_external_speculative_greedy,
    generate_greedy,
    generate_mtp_greedy,
    generate_multimodal_greedy,
)
from engine.model import DecoderModel
from engine.mtp import NativeMTP, build_mtp
from engine.pixel_worker import ExternalDraftProposer
from engine.schedule import FfnKind, MixerKind
from engine.structured import StructuredOutputError
from engine.tokenizer import Tokenizer
from engine.vision import validate_qwen35_vision_weights
from engine.vision_mm import validate_vision_weights, vision_prefixes
from engine.weights import count_params, load_hf_prefixes, load_weights


@dataclass(frozen=True)
class Capabilities:
    """What this checkpoint can do — agents branch on these flags."""

    recipe_id: str
    model_type: str
    architectures: tuple[str, ...]
    can_run: bool
    missing: tuple[str, ...]
    dense_mlp: bool
    moe: bool
    mamba2: bool
    attention: bool
    rope: bool
    mtp: bool
    nvfp4: bool
    fp8: bool
    hybrid_pattern: str | None
    num_layers: int
    hidden_size: int
    vocab_size: int
    max_position_embeddings: int
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_capabilities(model_dir: str | Path) -> Capabilities:
    """Parse config only — no weight load. Safe for agents to probe first.

    Raises UnsupportedRecipeError if config.json is not a recipe we implement.
    """
    model_dir = Path(model_dir)
    config = ModelConfig.from_pretrained(model_dir)
    recipe_id = config.recipe_id or detect_recipe_id(config.raw)
    layers = config.layers
    has_attn = any(s.mixer == MixerKind.ATTENTION for s in layers)
    has_mamba = any(s.mixer == MixerKind.MAMBA2 for s in layers)
    has_moe = any(s.ffn == FfnKind.MOE for s in layers)
    has_dense = any(s.ffn == FfnKind.DENSE_MLP for s in layers)
    rope = config.pos_kind == "rope"

    quant_cfg = None
    hf_qcfg = model_dir / "hf_quant_config.json"
    if hf_qcfg.is_file():
        try:
            quant_cfg = json.loads(hf_qcfg.read_text(encoding="utf-8"))
        except Exception:
            quant_cfg = None
    nvfp4, fp8, mtp = detect_quant_flags(
        config.raw or {}, model_dir.name, quant_config=quant_cfg
    )
    missing = detect_missing(config.raw or {}, model_dir.name)
    runnable = recipe_can_run(recipe_id, missing)

    notes: list[str] = []
    if has_mamba:
        notes.append("mamba2 scheduled — sequential SSM path")
    if any(s.mixer == MixerKind.GATED_DELTANET for s in layers):
        notes.append("gated deltanet scheduled — chunked CUDA prefill + recurrent decode")
    if "vision" in missing:
        notes.append("vision advertised — text greedy only; vision tower not wired")
    if has_moe:
        notes.append("moe scheduled — router+shared expert path")
    if (model_dir / "chat_template.jinja").is_file() or (
        (model_dir / "tokenizer_config.json").is_file()
        and "chat_template" in (model_dir / "tokenizer_config.json").read_text(encoding="utf-8", errors="ignore")
    ):
        notes.append("chat template present — generate() wraps raw prompts")
    if (model_dir / "generation_config.json").is_file():
        notes.append("generation_config.json eos/stop ids used automatically")
    if "mtp_decode" in missing:
        notes.append("MTP advertised — greedy still works; speculative decode not wired")
    elif mtp:
        notes.append("native MTP available — lossless greedy speculative decode")
    vision_family = detect_vision_family(config.raw or {}, recipe_id)
    if vision_family == "qwen3_5":
        notes.append("image/video tower and multimodal M-RoPE available")
    elif vision_family is not None:
        notes.append("image/video tower and multimodal generate available")
    if nvfp4:
        notes.append("NVFP4 advertised — direct packed QuantWeight load (fused qgemv/qmoe_gemv on CUDA)")
    if fp8:
        notes.append("FP8 advertised — direct packed QuantWeight load (fused qgemv/qmoe_gemv on CUDA)")

    return Capabilities(
        recipe_id=recipe_id,
        model_type=config.model_type,
        architectures=config.architectures,
        can_run=runnable,
        missing=missing,
        dense_mlp=has_dense,
        moe=has_moe,
        mamba2=has_mamba,
        attention=has_attn,
        rope=rope,
        mtp=mtp,
        nvfp4=nvfp4,
        fp8=fp8,
        hybrid_pattern=config.hybrid_override_pattern,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        vocab_size=config.vocab_size,
        max_position_embeddings=config.max_position_embeddings,
        notes=tuple(notes),
    )


@dataclass
class Engine:
    """Loaded engine handle for agents."""

    model_dir: Path
    config: ModelConfig
    model: DecoderModel
    tokenizer: Tokenizer
    capabilities: Capabilities
    n_params: int
    vision_weights: dict[str, torch.Tensor] | None = None
    processor: Any | None = None
    mtp: NativeMTP | None = None
    draft_worker: ExternalDraftProposer | None = None
    last_mtp_stats: dict[str, int] | None = None
    last_spec_stats: dict[str, Any] | None = None
    last_json_stats: dict[str, int] | None = None
    quantization: dict[str, float] | None = None

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        use_cache: bool = True,
        apply_chat_template: bool | None = None,
        enable_thinking: bool = False,
        num_speculative_tokens: int = 0,
        draft_worker: ExternalDraftProposer | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        json_schema: Any = None,
    ) -> str:
        """Generate a completion. ``json_schema`` constrains it to valid JSON for that schema.

        With a schema, ``last_json_stats`` afterwards holds ``tokens`` and
        ``forced``. ``forced`` > 0 means ``max_new_tokens`` ran short and the
        tail of the value (often numbers cut to one digit) was written to fit.
        """
        _check_structured(json_schema, num_speculative_tokens, enable_thinking)
        self.last_json_stats = None if json_schema is None else {}
        active_draft = draft_worker if draft_worker is not None else self.draft_worker
        if num_speculative_tokens:
            if temperature > 0:
                raise ValueError("sampled speculative decode is not implemented; use temperature=0")
            if active_draft is not None:
                self.last_spec_stats = {}
                return "".join(
                    generate_external_speculative_greedy(
                        self.model,
                        active_draft,
                        self.tokenizer,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        num_speculative_tokens=num_speculative_tokens,
                        apply_chat_template=apply_chat_template,
                        enable_thinking=enable_thinking,
                        stats=self.last_spec_stats,
                    )
                )
            if self.mtp is None:
                raise RuntimeError("this engine was not loaded with an MTP head or external draft worker")
            self.last_mtp_stats = {}
            return "".join(
                generate_mtp_greedy(
                    self.model,
                    self.mtp,
                    self.tokenizer,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    num_speculative_tokens=num_speculative_tokens,
                    apply_chat_template=apply_chat_template,
                    enable_thinking=enable_thinking,
                    stats=self.last_mtp_stats,
                )
            )
        return "".join(
            generate_greedy(
                self.model,
                self.tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                apply_chat_template=apply_chat_template,
                enable_thinking=enable_thinking,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                json_schema=json_schema,
                stats=self.last_json_stats,
            )
        )

    def generate_json(
        self,
        prompt: str,
        schema: Any = True,
        *,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> Any:
        """Generate under ``schema`` and return the parsed value.

        ``schema`` is a JSON Schema dict (``True`` = any JSON value). Raises
        StructuredOutputError, carrying the raw text, only when the budget was
        too small to write even the shortest valid value. A value the budget
        cut short still parses; check ``last_json_stats["forced"]``.
        """
        text = self.generate(prompt, max_new_tokens=max_new_tokens, json_schema=schema, **kwargs)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise StructuredOutputError(
                f"reply is not complete JSON after {max_new_tokens} tokens: {e}", text
            ) from e

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        add_special_tokens: bool = True,
        use_cache: bool = True,
        apply_chat_template: bool | None = None,
        enable_thinking: bool = False,
        num_speculative_tokens: int = 0,
        draft_worker: ExternalDraftProposer | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        json_schema: Any = None,
        stop: Any = None,
        cancel: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        _check_structured(json_schema, num_speculative_tokens, enable_thinking)
        self.last_json_stats = None if json_schema is None else {}
        active_draft = draft_worker if draft_worker is not None else self.draft_worker
        if num_speculative_tokens:
            if temperature > 0:
                raise ValueError("sampled speculative decode is not implemented; use temperature=0")
            if active_draft is not None:
                self.last_spec_stats = {}
                yield from generate_external_speculative_greedy(
                    self.model,
                    active_draft,
                    self.tokenizer,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    num_speculative_tokens=num_speculative_tokens,
                    add_special_tokens=add_special_tokens,
                    apply_chat_template=apply_chat_template,
                    enable_thinking=enable_thinking,
                    stop=stop,
                    cancel=cancel,
                    meta=meta,
                    stats=self.last_spec_stats,
                )
                return
            if self.mtp is None:
                raise RuntimeError("this engine was not loaded with an MTP head or external draft worker")
            self.last_mtp_stats = {}
            yield from generate_mtp_greedy(
                self.model,
                self.mtp,
                self.tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                num_speculative_tokens=num_speculative_tokens,
                add_special_tokens=add_special_tokens,
                apply_chat_template=apply_chat_template,
                enable_thinking=enable_thinking,
                stats=self.last_mtp_stats,
                cancel=cancel,
                meta=meta,
            )
            return
        yield from generate_greedy(
            self.model,
            self.tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            add_special_tokens=add_special_tokens,
            use_cache=use_cache,
            apply_chat_template=apply_chat_template,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            json_schema=json_schema,
            stats=self.last_json_stats,
            stop=stop,
            cancel=cancel,
            meta=meta,
        )

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 32,
        enable_thinking: bool = False,
        num_speculative_tokens: int = 0,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Generate from Qwen processor-compatible text/image/video messages."""
        if self.processor is None or self.vision_weights is None:
            raise RuntimeError("this engine was not loaded with a vision tower")
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
        )
        if num_speculative_tokens:
            if self.mtp is None:
                raise RuntimeError("this engine was not loaded with an MTP head")
            if temperature > 0:
                raise ValueError("sampled MTP is not implemented; use temperature=0")
            self.last_mtp_stats = {}
            return "".join(
                generate_mtp_greedy(
                    self.model,
                    self.mtp,
                    self.tokenizer,
                    "",
                    max_new_tokens=max_new_tokens,
                    num_speculative_tokens=num_speculative_tokens,
                    stats=self.last_mtp_stats,
                    processor_inputs=dict(inputs),
                    vision_weights=self.vision_weights,
                )
            )
        return "".join(
            generate_multimodal_greedy(
                self.model,
                self.tokenizer,
                self.vision_weights,
                dict(inputs),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
        )

    def info(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "params": self.n_params,
            "device": str(self.model.device),
            "dtype": str(self.model.dtype),
            "config": self.config.summary(),
            "capabilities": self.capabilities.to_dict(),
        }


def _check_structured(json_schema: Any, num_speculative_tokens: int, enable_thinking: bool) -> None:
    if json_schema is None:
        return
    if num_speculative_tokens:
        raise ValueError("json_schema does not combine with MTP speculative decode yet")
    if enable_thinking:
        # The schema governs the whole reply, so an open <think> block could
        # never be written; the model would be forced straight into the JSON.
        raise ValueError("json_schema constrains the whole reply; pass enable_thinking=False")


_QUANT_BYTES_PER_PARAM = {"int4": 0.60, "nvfp4": 0.63, "fp8": 1.06}


def memory_preflight(
    model_dir: str | Path,
    *,
    device: str,
    dtype: str | None,
    quant: str | None,
    headroom: float = 0.92,
) -> dict[str, float]:
    """Refuse a load that cannot fit, instead of letting the box swap to death.

    The Spark shares one 128 GB pool between CPU and GPU, so an oversized load
    does not raise a clean CUDA OOM — it takes the whole machine down with it.
    Returns the estimate; raises MemoryError when it does not fit.
    """
    from engine.memory import available_bytes, total_bytes
    from engine.weights import checkpoint_profile

    try:
        profile = checkpoint_profile(model_dir)
    except Exception:
        return {}
    params = profile["numel"]
    per_param = 2.0
    if dtype in ("float32", "fp32", "float"):
        per_param = 4.0
    if quant:
        # Packing happens shard by shard during the load, so the estimate is the
        # packed model plus room for the shard being converted.
        per_param = _QUANT_BYTES_PER_PARAM.get(quant.lower(), per_param)
    native_packed = (
        bool(profile.get("native_quant"))
        and os.environ.get("INFER_DEQUANT_ON_LOAD", "0") != "1"
        and dtype not in ("float32", "fp32", "float")
    )
    if native_packed:
        resident = min(float(profile["bytes"]), params * per_param) if quant else float(profile["bytes"])
    else:
        resident = params * per_param
    # Two transients ride on top of the resident model: the shard being read and
    # converted, and — when the experts get stacked — one layer's worth of them
    # existing twice while the block is concatenated.
    transient = float(profile.get("shard_bytes", 0))
    if os.environ.get("INFER_MOE_STACK", "1") != "0":
        transient += float(profile.get("expert_layer_bytes", 0))
    want = resident + transient
    if device.startswith("cuda") and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        # On an integrated GPU the device pool *is* the host pool, and the CUDA
        # driver's "free" counts only unused pages: after reading a 55 GB
        # checkpoint it reported 40 GB free where the kernel reported 122 GB
        # available of the same 131 GB, the difference being page cache it would
        # reclaim on demand. Taking the driver's word refused every model that
        # followed a large read — including the 30B this engine is aimed at.
        if getattr(torch.cuda.get_device_properties(0), "is_integrated", 0):
            host_free = available_bytes()
            if host_free is not None:
                free = max(free, host_free)
    else:
        free = available_bytes()
        total = total_bytes()
        if free is None:
            # No trustworthy reading of the pool: report, but do not refuse.
            free = total
        if free is None:
            return {"params": float(params), "estimate_gb": want / 1e9}
    report = {
        "params": float(params),
        "resident_gb": resident / 1e9,
        "transient_gb": transient / 1e9,
        "estimate_gb": want / 1e9,
        "free_gb": free / 1e9,
        "total_gb": total / 1e9,
    }
    if want > free * headroom:
        hint = (
            "load with quant='int4' (≈0.6 bytes/param)"
            if not quant
            else "use a smaller checkpoint"
        )
        raise MemoryError(
            f"{Path(model_dir).name} needs ~{want / 1e9:.1f} GB "
            f"({resident / 1e9:.1f} resident + {transient / 1e9:.1f} transient) but only "
            f"{free / 1e9:.1f} GB is free ({total / 1e9:.0f} GB pool); {hint}. "
            "Set INFER_SKIP_PREFLIGHT=1 to try anyway."
        )
    return report


def load_engine(
    model_dir: str | Path,
    *,
    device: str | None = None,
    dtype: str | None = None,
    quant: str | None = None,
    quant_group: int | None = None,
) -> Engine:
    """One-call load for agents: folder → detect recipe → weights → tokenizer.

    ``quant`` packs the projection weights after load (``int4``, ``nvfp4``,
    ``fp8``); ``INFER_QUANT`` sets the same thing from the environment. Decode
    is bandwidth bound, so this is the difference between reading 14 GB and
    4 GB per token on a 7B model.
    """
    model_dir = Path(model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)

    caps = inspect_capabilities(model_dir)
    if not caps.can_run:
        raise UnsupportedRecipeError(
            f"cannot load {model_dir.name}: recipe={caps.recipe_id} "
            f"missing={list(caps.missing)}. inspect_capabilities() for details."
        )

    config = ModelConfig.from_pretrained(model_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    quant = quant if quant is not None else os.environ.get("INFER_QUANT")
    if quant and quant.lower() in {"", "none", "off", "0", "bf16"}:
        quant = None
    if os.environ.get("INFER_SKIP_PREFLIGHT") != "1":
        memory_preflight(model_dir, device=device, dtype=dtype, quant=quant)

    group = quant_group or int(os.environ.get("INFER_QUANT_GROUP", "128"))
    min_numel = os.environ.get("INFER_QUANT_MIN_NUMEL")
    weights = load_weights(
        model_dir,
        config,
        device=device,
        dtype=dtype,
        quant=quant.lower() if quant else None,
        quant_group=group,
        quant_min_numel=int(min_numel) if min_numel else None,
    )
    # Stack after packing: concatenating packed expert rows is exact, and the
    # grouped GEMV wants one block per projection either way.
    if os.environ.get("INFER_MOE_STACK", "1") != "0":
        from engine.quantize import adopt_packed_experts, stack_moe_experts

        stack_moe_experts(weights)
        adopt_packed_experts(
            weights, transposed=config.moe_kind in {"gpt_oss", "llama4"}
        )
    quant_report = None
    if quant:
        from engine.quantize import quantization_report, quantize_state_dict

        # Anything the streaming pass could not pack (a tied head materialized
        # after the shards, a stack that stayed dense) gets packed here.
        weights = quantize_state_dict(
            weights,
            kind=quant.lower(),
            group_size=group,
            **({"min_numel": int(min_numel)} if min_numel else {}),
        )
        quant_report = quantization_report(weights)
    else:
        from engine.quantize import quantization_report
        from engine.qweight import QuantWeight

        has_packed = any(isinstance(v, QuantWeight) for v in weights.values()) or any(
            isinstance(inner, QuantWeight)
            for v in weights.values()
            if isinstance(v, dict)
            for block in v.values()
            if isinstance(block, dict)
            for inner in block.values()
        )
        if has_packed:
            quant_report = quantization_report(weights)
    model = DecoderModel(config, weights)
    tokenizer = Tokenizer.from_pretrained(model_dir)
    vision_weights = None
    processor = None
    mtp = None
    vision_family = detect_vision_family(config.raw or {}, config.recipe_id)
    if vision_family is not None:
        vision_weights = load_hf_prefixes(
            model_dir, vision_prefixes(vision_family), device=device, dtype=dtype
        )
        if vision_family == "qwen3_5":
            validate_qwen35_vision_weights(
                vision_weights, config.raw["vision_config"]
            )
        else:
            validate_vision_weights(vision_family, vision_weights, config.raw)
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(str(model_dir))
    if config.num_nextn_predict_layers:
        hf_mtp = None
        if config.recipe_id == "qwen3_5":
            hf_mtp = load_hf_prefixes(
                model_dir, ("mtp.",), device=device, dtype=dtype
            )
        mtp = build_mtp(config, weights, hf_mtp)
    total_params = count_params(weights)
    if vision_weights:
        total_params += count_params(vision_weights)
    if mtp is not None:
        total_params += count_params(mtp.root) + count_params(mtp.weights)
    return Engine(
        model_dir=model_dir,
        config=config,
        model=model,
        tokenizer=tokenizer,
        capabilities=caps,
        n_params=total_params,
        vision_weights=vision_weights,
        processor=processor,
        mtp=mtp,
        quantization=quant_report,
    )
