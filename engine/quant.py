"""Load or dequantize pre-quantized NVFP4 / FP8 checkpoints.

NVIDIA ModelOpt checkpoints store NVFP4 layers as ``weight`` (uint8 nibbles
[N, K/2]), ``weight_scale`` (FP8 E4M3 per 16 values, [N, K/16]), and
``weight_scale_2`` (FP32 per-tensor global scale), and FP8 layers as
``weight`` (FP8 E4M3 [N, K]) plus ``weight_scale`` (FP32 scalar or per-row).
These map directly onto ``QuantWeight`` with no re-encoding and no dense BF16
materialization; legacy/unsupported layouts fall back to exact dequantization.
"""

from __future__ import annotations

import torch

# NVIDIA FP4 E2M1 codes (nibble 0..15) → float.
_FP4_E2M1 = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _is_fp8_dtype(dtype: torch.dtype) -> bool:
    return str(dtype).startswith("torch.float8")


def _decode_e4m3(tensor: torch.Tensor) -> torch.Tensor:
    """Decode uint8 or float8_e4m3fn storage to float32."""
    x = tensor.contiguous().view(torch.uint8).to(torch.int32)
    sign = torch.where((x & 0x80) != 0, -1.0, 1.0)
    exp = (x >> 3) & 0x0F
    mant = x & 0x07
    is_zero = (exp == 0) & (mant == 0)
    is_sub = (exp == 0) & (mant != 0)
    is_nan = (exp == 15) & (mant == 7)
    mag = torch.where(
        is_sub,
        (mant.float() / 8.0) * (2.0**-6),
        torch.where(
            is_zero,
            torch.zeros_like(sign),
            (1.0 + mant.float() / 8.0)
            * torch.pow(torch.tensor(2.0, device=x.device), exp.float() - 7),
        ),
    )
    return torch.where(is_nan, torch.full_like(sign, float("nan")), sign * mag)


def pack_nvfp4(values: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float weights to NVFP4 nibbles + per-group FP32 scales (test helper)."""
    orig_shape = tuple(values.shape)
    flat = values.detach().float().reshape(-1)
    n = flat.numel()
    pad = (group_size - n % group_size) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    grouped = flat.view(-1, group_size)
    scales = grouped.abs().amax(dim=-1).clamp(min=1e-8) / 6.0
    q = grouped / scales.unsqueeze(-1)
    table = _FP4_E2M1.to(device=q.device)
    idx = (q.unsqueeze(-1) - table.view(1, 1, -1)).abs().argmin(dim=-1)
    low = idx[:, 0::2]
    high = idx[:, 1::2]
    packed = (low + (high << 4)).to(torch.uint8).reshape(-1)
    if orig_shape and orig_shape[-1] % 2 == 0:
        packed = packed.view(*orig_shape[:-1], orig_shape[-1] // 2)
    return packed, scales.float()


def pack_modelopt_nvfp4(
    values: torch.Tensor, group_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] weights into ModelOpt NVFP4: (uint8, float8_e4m3fn, float32)."""
    from engine.qweight import quantize_nvfp4

    qw = quantize_nvfp4(values, group_size=group_size)
    assert qw.scales is not None
    fp8_scales = qw.scales.view(torch.float8_e4m3fn)
    scale_2 = torch.tensor(qw.global_scale, dtype=torch.float32, device=values.device)
    return qw.qweight, fp8_scales, scale_2


def pack_modelopt_fp8(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, K] weights into ModelOpt per-tensor FP8: (float8_e4m3fn, float32)."""
    from engine.qweight import _fp8_e4m3_encode_signed

    wf = values.detach().float()
    amax = wf.abs().max().clamp_min(1e-12)
    scale = amax / 448.0
    scaled = (wf / scale).clamp(-448.0, 448.0)
    codes = _fp8_e4m3_encode_signed(scaled).view(torch.float8_e4m3fn)
    return codes, scale.to(dtype=torch.float32)


def dequant_nvfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, ...],
    group_size: int = 16,
    scale_2: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Unpack uint8 nibbles + per-group scales (+ optional weight_scale_2) → float32."""
    table = _FP4_E2M1.to(device=packed.device)
    packed_u = packed.reshape(-1).to(torch.uint8)
    low = packed_u & 0x0F
    high = packed_u >> 4
    codes = torch.stack((low, high), dim=1).reshape(-1)
    n = 1
    for d in shape:
        n *= d
    codes = codes[:n]
    vals = table[codes.long()]
    n_pad = ((n + group_size - 1) // group_size) * group_size
    if vals.numel() < n_pad:
        vals = torch.nn.functional.pad(vals, (0, n_pad - vals.numel()))
    grouped = vals[:n_pad].view(-1, group_size)
    if _is_fp8_dtype(scales.dtype) or scales.dtype == torch.uint8:
        scales_f = _decode_e4m3(scales).reshape(-1)[: grouped.shape[0]]
    else:
        scales_f = scales.reshape(-1).float()[: grouped.shape[0]]
    if scale_2 is not None:
        gs = (
            float(scale_2.float().reshape(-1)[0].item())
            if isinstance(scale_2, torch.Tensor)
            else float(scale_2)
        )
        scales_f = scales_f * gs
    out = (grouped * scales_f.unsqueeze(-1)).reshape(-1)[:n]
    return out.view(*shape)


def dequant_fp8(tensor: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Interpret uint8/float8 storage as E4M3FN, applying tensor/row/2D-block scale."""
    if tensor.dtype in {torch.float16, torch.bfloat16, torch.float32}:
        out = tensor.float()
    else:
        out = _decode_e4m3(tensor)
    if scale is None:
        return out
    sf = scale.float().to(device=out.device)
    if sf.numel() == 1:
        return out * sf.reshape(-1)[0]
    if out.dim() == 2:
        rows, cols = out.shape
        if sf.shape == (rows,) or sf.shape == (rows, 1):
            return out * sf.reshape(rows, 1)
        if sf.dim() == 2 and rows % sf.shape[0] == 0 and cols % sf.shape[1] == 0:
            br = rows // sf.shape[0]
            bc = cols // sf.shape[1]
            return out * sf.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
    return out * sf


def try_as_quant_weight(
    engine_name: str,
    tensor: torch.Tensor,
    scale: torch.Tensor | None,
    scale_2: torch.Tensor | None,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
):
    """Wrap a native ModelOpt NVFP4/FP8 tensor directly as a ``QuantWeight``.

    Returns None when the tensor is not a supported native packed layout (for
    example embeddings, legacy FP32-scale NVFP4, or 2D block-scaled FP8) so the
    caller can fall back to dense dequantization.
    """
    from engine.qweight import QuantWeight

    if engine_name == "embed.weight" or tensor.dim() != 2:
        return None

    # ModelOpt NVFP4: uint8 [N, K/2] + FP8 E4M3 weight_scale [N, K/group] + FP32 weight_scale_2.
    if (
        tensor.dtype == torch.uint8
        and scale is not None
        and scale_2 is not None
        and (_is_fp8_dtype(scale.dtype) or scale.dtype == torch.uint8)
        and scale.dim() == 2
    ):
        out_features = int(tensor.shape[0])
        in_features = int(tensor.shape[1]) * 2
        if int(scale.shape[0]) == out_features and in_features % int(scale.shape[1]) == 0:
            group_size = in_features // int(scale.shape[1])
            return QuantWeight(
                kind="nvfp4",
                qweight=tensor.to(device=device).contiguous(),
                scales=scale.contiguous().view(torch.uint8).to(device=device).contiguous(),
                zeros=None,
                channel_scale=None,
                global_scale=float(scale_2.float().reshape(-1)[0].item()),
                out_features=out_features,
                in_features=in_features,
                group_size=group_size,
                compute_dtype=compute_dtype,
            )
        return None

    # ModelOpt / HF FP8: float8_e4m3fn [N, K] + scalar or per-row weight_scale.
    if _is_fp8_dtype(tensor.dtype):
        out_features, in_features = int(tensor.shape[0]), int(tensor.shape[1])
        channel_scale: torch.Tensor | None = None
        global_scale = 1.0
        if scale is not None:
            if scale.numel() == 1:
                global_scale = float(scale.float().reshape(-1)[0].item())
            elif scale.shape == (out_features,) or scale.shape == (out_features, 1):
                channel_scale = (
                    scale.float().reshape(out_features).to(device=device).contiguous()
                )
            else:
                # 2D block-wise FP8 scales (e.g. DeepSeek-V3) fall back to dequant.
                return None
        return QuantWeight(
            kind="fp8",
            qweight=tensor.contiguous().view(torch.uint8).to(device=device).contiguous(),
            scales=None,
            zeros=None,
            channel_scale=channel_scale,
            global_scale=global_scale,
            out_features=out_features,
            in_features=in_features,
            group_size=in_features,
            compute_dtype=compute_dtype,
        )

    return None


def dequant_single(
    name: str,
    tensor: torch.Tensor,
    scale: torch.Tensor | None,
    scale_2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize one HF tensor using its companion scale(s), or return it unchanged."""
    if tensor.dtype == torch.uint8 and scale is not None:
        if tensor.dim() >= 1:
            unpacked_shape = (*tuple(tensor.shape[:-1]), int(tensor.shape[-1]) * 2)
        else:
            unpacked_shape = (tensor.numel() * 2,)
        group_size = 16
        if scale.dim() == 2 and tensor.dim() == 2 and unpacked_shape[1] % int(scale.shape[1]) == 0:
            group_size = unpacked_shape[1] // int(scale.shape[1])
        return dequant_nvfp4(
            tensor, scale, unpacked_shape, group_size=group_size, scale_2=scale_2
        )
    if _is_fp8_dtype(tensor.dtype) or (
        tensor.dtype == torch.uint8 and scale is None and "fp8" in name.lower()
    ):
        return dequant_fp8(tensor, scale)
    if scale is not None and tensor.dtype in {torch.float16, torch.bfloat16, torch.float32}:
        return tensor.float() * scale.float().reshape(-1)[0]
    return tensor


def maybe_dequant_state(
    hf_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Replace packed NVFP4/FP8 weights with float tensors; drop aux scale keys."""
    from engine.maps import is_quant_aux

    scales: dict[str, torch.Tensor] = {}
    scales_2: dict[str, torch.Tensor] = {}
    for name, tensor in hf_state.items():
        if name.endswith(".weight_scale_inv"):
            base = name[: -len(".weight_scale_inv")] + ".weight"
            scales[base] = tensor
        elif name.endswith(".weight_scale"):
            base = name[: -len(".weight_scale")] + ".weight"
            scales[base] = tensor
        elif name.endswith(".weight_scale_2"):
            base = name[: -len(".weight_scale_2")] + ".weight"
            scales_2[base] = tensor

    out: dict[str, torch.Tensor] = {}
    for name, tensor in hf_state.items():
        if is_quant_aux(name):
            continue
        out[name] = dequant_single(name, tensor, scales.get(name), scales_2.get(name))
    return out
