"""Load safetensors / GGUF, rename HF keys → engine keys, cast, place on device."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from engine.config import ModelConfig
from engine.maps import is_ignored_hf_name, is_quant_aux, map_gguf_name, map_hf_name
from engine.memory import check_floor
from engine.quant import dequant_single, maybe_dequant_state, try_as_quant_weight

_map_hf_name = map_hf_name
_map_llama_hf_name = map_hf_name


def _resolve_dtype(name: str) -> torch.dtype:
    key = name.lower().replace("torch.", "")
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"unsupported torch_dtype={name!r}")
    return mapping[key]


def _shard_paths(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single = model_dir / "model.safetensors"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map: dict[str, str] = index["weight_map"]
        return sorted({model_dir / shard for shard in weight_map.values()})
    if single.is_file():
        return [single]
    shards = sorted(model_dir.glob("model-*.safetensors"))
    if shards:
        return shards
    raise FileNotFoundError(
        f"no safetensors weights under {model_dir} "
        "(expected model.safetensors or sharded model-*.safetensors)"
    )


def load_weight_index(model_dir: str | Path) -> dict[str, str]:
    """HF name → shard filename (no tensor load)."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            return dict(json.load(f)["weight_map"])
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as f:
            return {k: single.name for k in f.keys()}
    raise FileNotFoundError(f"no weight index under {model_dir}")


def load_hf_prefixes(
    model_dir: str | Path,
    prefixes: tuple[str, ...],
    *,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Load only matching HF tensors without deserializing unrelated shard members."""
    model_dir = Path(model_dir)
    device = torch.device(device)
    if isinstance(dtype, str):
        dtype = _resolve_dtype(dtype)

    index = load_weight_index(model_dir)
    selected = {
        name: shard
        for name, shard in index.items()
        if any(name.startswith(prefix) for prefix in prefixes)
    }
    if not selected:
        raise KeyError(f"no checkpoint tensors match prefixes={prefixes!r}")

    by_shard: dict[str, list[str]] = {}
    for name, shard in selected.items():
        by_shard.setdefault(shard, []).append(name)

    out: dict[str, torch.Tensor] = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for name in names:
                tensor = f.get_tensor(name)
                target_dtype = dtype or tensor.dtype
                out[name] = tensor.to(device=device, dtype=target_dtype)
    return out


def _maybe_transpose(name: str, tensor: torch.Tensor, config: ModelConfig) -> torch.Tensor:
    """GPT-2 Conv1D is stored [in, out]; engine Linear wants [out, in]."""
    if name.endswith("e_score_correction_bias") and tensor.dim() > 1:
        tensor = tensor.reshape(-1)
    if config.recipe_id != "gpt2":
        return tensor
    if name.endswith((".attn.c_attn.weight", ".attn.c_proj.weight", ".mlp.c_fc.weight", ".mlp.c_proj.weight")):
        if tensor.dim() == 2:
            return tensor.t().contiguous()
    return tensor


def _iter_hf_names(hf_names: list[str] | set[str]) -> list[str]:
    return [n for n in sorted(hf_names) if not is_quant_aux(n)]


def _expected_shapes(config: ModelConfig, engine_names) -> dict[str, tuple[int, ...]]:
    """Blueprint shapes, with checkpoint-chosen layouts (split GDN conv, 3D Nemotron experts)."""
    expected = config.expected_shapes()
    split = any(str(n).endswith(".gdn.q_conv1d.weight") for n in engine_names)
    expected.update(config.gdn_conv_shapes(split=split))
    if config.recipe_id == "nemotron_h" and any(
        str(n).endswith(".moe.experts.up.weight") for n in engine_names
    ):
        n_e = config.n_routed_experts or 0
        mi = config.moe_intermediate_size or config.intermediate_size
        in_dim = config.moe_latent_size or config.hidden_size
        for spec in config.layers:
            p = f"layers.{spec.index}"
            if f"{p}.moe.experts.up.weight" not in engine_names:
                continue
            for e in range(n_e):
                expected.pop(f"{p}.moe.experts.{e}.up.weight", None)
                expected.pop(f"{p}.moe.experts.{e}.down.weight", None)
            expected[f"{p}.moe.experts.up.weight"] = (n_e, mi, in_dim)
            expected[f"{p}.moe.experts.down.weight"] = (n_e, in_dim, mi)
    return expected


def validate_name_map(
    config: ModelConfig, hf_names: list[str] | set[str]
) -> dict[str, str]:
    """Map all HF names; ensure they cover expected_shapes exactly.

    Returns engine_name → hf_name. Raises on unknown / missing / extra keys.
    Quant scale/zero tensors are ignored (consumed during dequant).
    """
    mapped: dict[str, str] = {}
    unknown: list[str] = []
    for hf_name in _iter_hf_names(hf_names):
        engine_name = map_hf_name(hf_name, config)
        if engine_name is None:
            if is_ignored_hf_name(hf_name, config) or (
                map_gguf_name(hf_name) is None and hf_name.startswith(
                    ("rope_", "blk.")
                )
            ):
                continue
            unknown.append(hf_name)
            continue
        if engine_name in mapped:
            raise RuntimeError(
                f"name map collision on {engine_name}: "
                f"{mapped[engine_name]} vs {hf_name}"
            )
        mapped[engine_name] = hf_name

    if unknown:
        preview = ", ".join(unknown[:8])
        more = f" (+{len(unknown) - 8} more)" if len(unknown) > 8 else ""
        raise KeyError(f"unmapped HF tensors: {preview}{more}")

    expected = set(_expected_shapes(config, mapped))
    got = set(mapped)
    if config.tie_word_embeddings:
        expected.discard("lm_head.weight")

    missing = sorted(expected - got)
    extra = sorted(got - expected)
    # MTP extras mapped under mtp.* are allowed even if not in expected
    extra = [e for e in extra if not e.startswith("mtp.")]
    if config.tie_word_embeddings:
        # Several tied checkpoints (Qwen3) still ship the duplicate head.
        extra = [e for e in extra if e != "lm_head.weight"]
    if missing:
        raise KeyError(f"missing weights after map: {missing[:12]}")
    if extra:
        raise KeyError(f"unexpected weights after map: {extra[:12]}")
    return mapped


def validate_qwen35_checkpoint_metadata(
    model_dir: str | Path, config: ModelConfig
) -> dict[str, int]:
    """Validate every real Qwen3.5 tensor name/shape from safetensors headers."""
    if config.recipe_id != "qwen3_5":
        raise ValueError("Qwen3.5 metadata validation requires its recipe")
    model_dir = Path(model_dir)
    index = load_weight_index(model_dir)
    by_shard: dict[str, list[str]] = {}
    for name, shard in index.items():
        by_shard.setdefault(shard, []).append(name)
    hf_shapes: dict[str, tuple[int, ...]] = {}
    for shard, names in by_shard.items():
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for name in names:
                hf_shapes[name] = tuple(f.get_slice(name).get_shape())

    mapped = validate_name_map(config, set(index))
    expected_text = config.expected_shapes()
    for engine_name, hf_name in mapped.items():
        expected = expected_text[engine_name]
        if hf_shapes[hf_name] != expected:
            raise ValueError(
                f"{hf_name}: got {hf_shapes[hf_name]}, expected {expected}"
            )

    from engine.mtp import qwen35_mtp_expected_shapes
    from engine.vision import qwen35_vision_expected_shapes

    vision_config = config.raw.get("vision_config")
    expected_vision = (
        qwen35_vision_expected_shapes(vision_config)
        if isinstance(vision_config, dict)
        else {}
    )
    expected_mtp = qwen35_mtp_expected_shapes(config)
    for label, expected in (
        ("vision", expected_vision),
        ("MTP", expected_mtp),
    ):
        actual = {
            name: shape
            for name, shape in hf_shapes.items()
            if name in expected
        }
        missing = sorted(set(expected) - set(actual))
        if missing:
            raise KeyError(f"{label} metadata missing tensors: {missing[:8]}")
        for name, shape in expected.items():
            if actual[name] != shape:
                raise ValueError(
                    f"{name}: got {actual[name]}, expected {shape}"
                )

    expected_names = set(mapped.values()) | set(expected_vision) | set(expected_mtp)
    extras = sorted(set(hf_shapes) - expected_names)
    if extras:
        raise KeyError(f"unexpected Qwen3.5 checkpoint tensors: {extras[:8]}")
    return {
        "tensors": len(hf_shapes),
        "parameters": sum(math.prod(shape) for shape in hf_shapes.values()),
        "text_tensors": len(mapped),
        "vision_tensors": len(expected_vision),
        "mtp_tensors": len(expected_mtp),
    }


def load_hf_state_cpu(model_dir: str | Path) -> dict[str, torch.Tensor]:
    """Deserialize all shards → CPU tensors still keyed by HF names."""
    model_dir = Path(model_dir)
    state: dict[str, torch.Tensor] = {}
    for shard in _shard_paths(model_dir):
        piece = load_file(str(shard), device="cpu")
        overlap = set(state) & set(piece)
        if overlap:
            raise RuntimeError(f"duplicate tensors across shards: {sorted(overlap)[:5]}")
        state.update(piece)
    return state


def rename_state(
    hf_state: dict[str, torch.Tensor],
    config: ModelConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Apply HF → engine name map. Errors on unknown or colliding keys."""
    out: dict[str, torch.Tensor] = {}
    unknown: list[str] = []
    for hf_name, tensor in hf_state.items():
        engine_name = map_hf_name(hf_name, config)
        if engine_name is None:
            if is_ignored_hf_name(hf_name, config):
                continue
            unknown.append(hf_name)
            continue
        if engine_name in out:
            raise RuntimeError(f"name map collision on {engine_name}")
        out[engine_name] = tensor
    if unknown:
        preview = ", ".join(unknown[:8])
        more = f" (+{len(unknown) - 8} more)" if len(unknown) > 8 else ""
        raise KeyError(f"unmapped HF tensors: {preview}{more}")
    return out


def validate_shapes(config: ModelConfig, state: dict[str, torch.Tensor]) -> None:
    expected = _expected_shapes(config, state)
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    extra = [e for e in extra if not e.startswith("mtp.")]

    if config.tie_word_embeddings and "lm_head.weight" in missing:
        missing = [m for m in missing if m != "lm_head.weight"]
    if config.tie_word_embeddings and "lm_head.weight" in extra:
        extra = [e for e in extra if e != "lm_head.weight"]

    if missing:
        raise KeyError(f"missing weights after map: {missing[:12]}")
    if extra:
        raise KeyError(f"unexpected weights after map: {extra[:12]}")

    bad: list[str] = []
    for name, want in expected.items():
        if name not in state:
            continue
        got = tuple(state[name].shape)
        if got != want:
            bad.append(f"{name}: got {got}, want {want}")
    if config.tie_word_embeddings and "lm_head.weight" in state:
        if tuple(state["lm_head.weight"].shape) != tuple(state["embed.weight"].shape):
            bad.append("lm_head.weight shape != embed.weight (tie_word_embeddings)")
    if bad:
        raise ValueError("shape mismatches:\n  " + "\n  ".join(bad[:20]))


def apply_tied_embeddings(
    config: ModelConfig, state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Ensure lm_head exists; share storage with embed when tied."""
    if config.tie_word_embeddings:
        state = dict(state)
        state["lm_head.weight"] = state["embed.weight"]
    elif "lm_head.weight" not in state:
        raise KeyError("lm_head.weight missing and tie_word_embeddings is false")
    return state


_KEEP_FP32_SUFFIXES = (
    "e_score_correction_bias",
    "moe.gate.weight",
    ".A_log",
    ".dt_bias",
    ".D",
)


def cast_and_to_device(
    state: dict[str, torch.Tensor],
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move tensors to device/dtype; preserve embed↔lm_head tying by shared storage."""
    tied = (
        "lm_head.weight" in state
        and state["lm_head.weight"].data_ptr() == state["embed.weight"].data_ptr()
    )
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if tied and name == "lm_head.weight":
            continue
        # Keep router / SSM state parameters that are float32 in the checkpoint.
        if tensor.dtype == torch.float32 and name.endswith(_KEEP_FP32_SUFFIXES):
            out[name] = tensor.to(device=device)
        else:
            out[name] = tensor.to(device=device, dtype=dtype)
    if tied:
        out["lm_head.weight"] = out["embed.weight"]
    elif "lm_head.weight" in state and "lm_head.weight" not in out:
        out["lm_head.weight"] = state["lm_head.weight"].to(device=device, dtype=dtype)
    return out


def count_params(state: dict[str, torch.Tensor]) -> int:
    """Count unique parameter storage (tied lm_head not double-counted)."""
    seen: set[int] = set()
    total = 0
    for tensor in state.values():
        if isinstance(tensor, torch.Tensor):
            ptr = tensor.data_ptr()
        elif hasattr(tensor, "qweight"):
            # Packed weight: count the logical parameters it stands in for.
            ptr = tensor.qweight.data_ptr()
        elif isinstance(tensor, dict):
            # Stacked MoE experts, keyed by layer then projection. Either dense
            # blocks or packed ones, depending on whether quantization ran.
            for block in tensor.values():
                for value in block.values():
                    inner = getattr(value, "qweight", value)
                    if inner.data_ptr() not in seen:
                        seen.add(inner.data_ptr())
                        total += value.numel()
            continue
        else:
            continue
        if ptr in seen:
            continue
        seen.add(ptr)
        total += tensor.numel()
    return total


def _cast_one(
    name: str, tensor: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if tensor.dtype == torch.float32 and name.endswith(_KEEP_FP32_SUFFIXES):
        return tensor.to(device=device)
    return tensor.to(device=device, dtype=dtype)


def _pack_in_place(
    state: dict[str, object],
    name: str,
    *,
    kind: str,
    group_size: int,
    min_numel: int | None = None,
) -> None:
    """Replace one just-loaded tensor with its packed form, freeing the dense copy."""
    from engine.quantize import MIN_QUANT_NUMEL, eligible_for_quant, group_for_quant
    from engine.qweight import quantize

    tensor = state.get(name)
    floor = MIN_QUANT_NUMEL if min_numel is None else int(min_numel)
    if not isinstance(tensor, torch.Tensor) or not eligible_for_quant(name, tensor, floor):
        return
    group = group_for_quant(kind, int(tensor.shape[1]), group_size)
    if group is None:
        return
    packed = quantize(tensor, kind, group_size=group)
    state[name] = packed
    del tensor


_DTYPE_BYTES = {
    "F64": 8, "I64": 8,
    "F32": 4, "I32": 4,
    "F16": 2, "BF16": 2, "I16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
}

_LAYER_EXPERT = re.compile(r"\.(\d+)\.[^.]*.*expert")


def _quant_aux_role(hf_name: str) -> tuple[str, str] | None:
    """If ``hf_name`` is a weight scale tensor, return (base_weight_key, role)."""
    if hf_name.endswith(".weight_scale_inv"):
        return hf_name[: -len(".weight_scale_inv")] + ".weight", "scale"
    if hf_name.endswith(".weight_scale"):
        return hf_name[: -len(".weight_scale")] + ".weight", "scale"
    if hf_name.endswith(".weight_scale_2"):
        return hf_name[: -len(".weight_scale_2")] + ".weight", "scale2"
    return None


def checkpoint_profile(model_dir: str | Path) -> dict[str, int]:
    """Shapes and dtypes from the shard headers, without reading the tensors.

    Safetensors keeps its metadata at the head of the file, so this costs a few
    kilobytes of IO instead of a load, which is what makes it usable as a
    preflight check before committing to a 60 GB model. Besides the totals it
    reports the two transients a load adds on top of the resident model: the
    largest shard, and the largest single layer's worth of experts (which the
    MoE stacking pass concatenates before it can free the parts).
    """
    from safetensors import safe_open

    numel = 0
    total = 0
    largest_shard = 0
    experts: dict[str, int] = {}
    native_quant = 0
    scale_bases: set[str] = set()
    shard_headers: list[list[tuple[str, int, str]]] = []

    for shard in _shard_paths(Path(model_dir)):
        entries: list[tuple[str, int, str]] = []
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                sliced = f.get_slice(key)
                count = 1
                for dim in sliced.get_shape():
                    count *= int(dim)
                dt = str(sliced.get_dtype()).upper()
                entries.append((key, count, dt))
                aux = _quant_aux_role(key)
                if aux is not None:
                    scale_bases.add(aux[0])
        shard_headers.append(entries)

    for entries in shard_headers:
        shard_bytes = 0
        for key, count, dt in entries:
            width = _DTYPE_BYTES.get(dt, 2)
            nbytes = count * width
            total += nbytes
            shard_bytes += nbytes
            if is_quant_aux(key):
                found = _LAYER_EXPERT.search(key)
                if found:
                    layer = found.group(1)
                    experts[layer] = experts.get(layer, 0) + nbytes
                continue
            if dt == "U8" and key in scale_bases:
                native_quant = 1
                numel += count * 2
            else:
                if dt in {"F8_E4M3", "F8_E5M2"}:
                    native_quant = 1
                numel += count
            found = _LAYER_EXPERT.search(key)
            if found:
                layer = found.group(1)
                experts[layer] = experts.get(layer, 0) + nbytes
        largest_shard = max(largest_shard, shard_bytes)
    return {
        "numel": numel,
        "bytes": total,
        "shard_bytes": largest_shard,
        "expert_layer_bytes": max(experts.values()) if experts else 0,
        "native_quant": native_quant,
    }


def checkpoint_numel(model_dir: str | Path) -> int:
    """Total elements in the checkpoint, read from shard headers only."""
    return checkpoint_profile(model_dir)["numel"]


def load_weights(
    model_dir: str | Path,
    config: ModelConfig,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype | None = None,
    quant: str | None = None,
    quant_group: int = 128,
    quant_min_numel: int | None = None,
) -> dict[str, torch.Tensor]:
    """Deserialize shard-by-shard onto device so we do not hold a CPU+GPU copy.

    Native ModelOpt NVFP4 / FP8 tensors stay packed as ``QuantWeight`` directly
    from the safetensors bytes (including when a weight and its scale tensors
    span a shard boundary, as in ``NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4``).
    Set ``INFER_DEQUANT_ON_LOAD=1`` to unpack them to ``dtype`` instead.

    With ``quant`` set, dense tensors are packed as they arrive and the dense
    copy is dropped immediately, so peak memory tracks the packed model plus
    one shard rather than the full BF16 checkpoint.
    """
    model_dir = Path(model_dir)
    device = torch.device(device)
    if dtype is None:
        dtype = _resolve_dtype(config.torch_dtype)
    elif isinstance(dtype, str):
        dtype = _resolve_dtype(dtype)

    from engine.gguf import find_gguf, load_gguf_state

    gguf = find_gguf(model_dir)
    has_st = (model_dir / "model.safetensors").is_file() or (
        model_dir / "model.safetensors.index.json"
    ).is_file() or bool(list(model_dir.glob("model-*.safetensors")))

    if gguf is not None and not has_st:
        _meta, state = load_gguf_state(gguf)
        if config.tie_word_embeddings:
            expected = set(config.expected_shapes())
            expected.discard("lm_head.weight")
        else:
            expected = set(config.expected_shapes())
        validate_shapes(config, state)
        state = apply_tied_embeddings(config, state)
        return {k: _cast_one(k, v, dtype, device) for k, v in state.items()}

    index = load_weight_index(model_dir)
    validate_name_map(config, index.keys())

    # Identify any weight whose companion scale(s) sit in a different shard.
    expected_aux: dict[str, set[str]] = {}
    base_shards: dict[str, set[str]] = {}
    for hf_name, shard_name in index.items():
        aux = _quant_aux_role(hf_name)
        if aux is not None:
            base, role = aux
            if base in index:
                expected_aux.setdefault(base, set()).add(role)
                base_shards.setdefault(base, {index[base]}).add(shard_name)
    cross_shard: set[str] = {
        base for base, seen in base_shards.items() if len(seen) > 1
    }

    keep_packed = os.environ.get("INFER_DEQUANT_ON_LOAD", "0") != "1"
    shards = _shard_paths(model_dir)
    state: dict[str, torch.Tensor] = {}
    pending: dict[str, dict[str, torch.Tensor]] = {}

    def _finalize(
        hf_name: str,
        tensor: torch.Tensor,
        scale: torch.Tensor | None,
        scale_2: torch.Tensor | None,
    ) -> None:
        if is_ignored_hf_name(hf_name, config):
            return
        engine_name = map_hf_name(hf_name, config)
        if engine_name is None:
            raise KeyError(f"unmapped HF tensor during load: {hf_name}")
        if engine_name in state:
            raise RuntimeError(f"name map collision on {engine_name}")
        has_quant_meta = (
            scale is not None
            or scale_2 is not None
            or str(tensor.dtype).startswith("torch.float8")
            or (tensor.dtype == torch.uint8 and "fp8" in hf_name.lower())
        )
        if keep_packed and has_quant_meta:
            qw = try_as_quant_weight(
                engine_name,
                tensor,
                scale,
                scale_2,
                device=device,
                compute_dtype=dtype,
            )
            if qw is not None:
                state[engine_name] = qw  # type: ignore[assignment]
                return
        if has_quant_meta:
            tensor = dequant_single(hf_name, tensor, scale, scale_2)
        tensor = _maybe_transpose(engine_name, tensor, config)
        state[engine_name] = _cast_one(engine_name, tensor, dtype, device)
        if quant:
            _pack_in_place(
                state,
                engine_name,
                kind=quant,
                group_size=quant_group,
                min_numel=quant_min_numel,
            )

    for i, shard in enumerate(shards, start=1):
        print(f"  shard {i}/{len(shards)} {shard.name}", flush=True)
        piece = load_file(str(shard), device="cpu")
        local_scales: dict[str, torch.Tensor] = {}
        local_scales_2: dict[str, torch.Tensor] = {}
        local_weights: list[tuple[str, torch.Tensor]] = []

        for hf_name, tensor in piece.items():
            aux = _quant_aux_role(hf_name)
            if aux is not None:
                base, role = aux
                if base in cross_shard:
                    slot = pending.setdefault(base, {})
                    slot[role] = tensor
                    if "weight" in slot and expected_aux.get(base, set()).issubset(slot):
                        ready = pending.pop(base)
                        _finalize(base, ready["weight"], ready.get("scale"), ready.get("scale2"))
                elif role == "scale":
                    local_scales[base] = tensor
                else:
                    local_scales_2[base] = tensor
                continue
            if is_quant_aux(hf_name):
                continue
            if hf_name in cross_shard:
                slot = pending.setdefault(hf_name, {})
                slot["weight"] = tensor
                if expected_aux.get(hf_name, set()).issubset(slot):
                    ready = pending.pop(hf_name)
                    _finalize(hf_name, ready["weight"], ready.get("scale"), ready.get("scale2"))
                continue
            local_weights.append((hf_name, tensor))

        for hf_name, tensor in local_weights:
            _finalize(
                hf_name,
                tensor,
                local_scales.get(hf_name),
                local_scales_2.get(hf_name),
            )
        del local_weights, local_scales, local_scales_2, piece
        # One shard in, one chance to stop: the next shard needs about as much
        # room as the one just consumed.
        check_floor(f"shard {i}/{len(shards)}")

    for hf_name, slot in list(pending.items()):
        if "weight" in slot:
            _finalize(hf_name, slot["weight"], slot.get("scale"), slot.get("scale2"))
    pending.clear()

    validate_shapes(config, state)
    state = apply_tied_embeddings(config, state)
    return state
