"""Token generation — greedy or sampled; KV / hybrid RuntimeState."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import threading
import time
from typing import Any

import torch

from engine.graph import GraphDecoder
from engine.model import DecoderModel
from engine.mtp import NativeMTP
from engine.pixel_worker import DraftWorkerError, ExternalDraftProposer
from engine.sample import SamplingParams, make_generator, select_next_id
from engine.structured import json_constraint
from engine.tokenizer import Tokenizer
from engine.vision import multimodal_embeddings


def _eos_id_set(eos_token_id: int | list[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {int(eos_token_id)}
    return {int(x) for x in eos_token_id}


def _delta_piece(tokenizer: Tokenizer, gen_ids: list[int], prev: str) -> tuple[str, str]:
    """Decode the whole generated span so BPE fragments reassemble correctly.

    A trailing U+FFFD means a character's bytes are still arriving. Nothing is
    emitted until it completes: byte-fallback decoders replace the whole run of
    byte tokens meanwhile, so even text already sent can read as U+FFFD.
    """
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if text.endswith("\ufffd"):
        return prev, ""
    if text.startswith(prev):
        return text, text[len(prev) :]
    return text, text if not prev else text


def _sampling_params(
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> SamplingParams:
    return SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)


class _StopMatcher:
    """Hold back just enough tail characters to catch multi-token stop sequences."""

    def __init__(self, sequences: Sequence[str] | None) -> None:
        self.sequences = tuple(s for s in (sequences or ()) if s)
        self._max_len = max((len(s) for s in self.sequences), default=0)
        self._buf = ""
        self.matched: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.sequences)

    def feed(self, piece: str) -> tuple[str, bool]:
        if not self.sequences:
            return piece, False
        self._buf += piece
        best_idx = -1
        best_seq: str | None = None
        for seq in self.sequences:
            idx = self._buf.find(seq)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
                best_seq = seq
        if best_idx != -1:
            out = self._buf[:best_idx]
            self._buf = ""
            self.matched = best_seq
            return out, True
        keep = self._max_len - 1
        if keep <= 0:
            out, self._buf = self._buf, ""
            return out, False
        if len(self._buf) <= keep:
            return "", False
        out = self._buf[:-keep]
        self._buf = self._buf[-keep:]
        return out, False

    def flush(self) -> str:
        out, self._buf = self._buf, ""
        return out


@torch.inference_mode()
def generate_greedy(
    model: DecoderModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    add_special_tokens: bool = True,
    use_cache: bool = True,
    apply_chat_template: bool | None = None,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    json_schema: Any = None,
    stats: dict[str, int] | None = None,
    stop: Sequence[str] | None = None,
    cancel: Callable[[], bool] | None = None,
    meta: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Yield decoded text pieces. temperature <= 0 is greedy argmax.

    If the folder shipped a chat template and `prompt` is a raw user string,
    wrap it automatically. Pass apply_chat_template=False to send raw tokens.

    ``json_schema`` (a JSON Schema dict, or True for any JSON value) restricts
    every step to tokens that keep the reply valid for it; generation stops as
    soon as the value is complete. See engine/structured.py. With a schema,
    ``stats`` gets ``tokens`` and ``forced``: how many of them the budget
    chose instead of the model.

    ``stop`` stops generation on any of the given strings (without emitting the
    matched stop sequence). ``cancel`` is polled before prefill and before each
    decode step; returning True aborts generation cleanly. ``meta`` receives
    ``prompt_tokens``, ``completion_tokens``, ``finish_reason``, and
    ``stop_sequence``.
    """
    params = _sampling_params(temperature, top_k, top_p, seed)
    generator = make_generator(params.seed, model.device)
    text, templated = tokenizer.format_for_generate(
        prompt,
        apply_chat_template=apply_chat_template,
        enable_thinking=enable_thinking,
    )
    add_bos = add_special_tokens and not templated
    ids = tokenizer.encode(text, add_special_tokens=add_bos)
    if not ids:
        raise ValueError("prompt encoded to empty token list")

    if meta is not None:
        meta.update(
            prompt_tokens=len(ids),
            completion_tokens=0,
            finish_reason="length",
            stop_sequence=None,
        )

    def _cancelled() -> bool:
        return cancel is not None and bool(cancel())

    if max_new_tokens <= 0:
        return
    if _cancelled():
        if meta is not None:
            meta["finish_reason"] = "cancelled"
        return

    device = model.device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    eos_ids = _eos_id_set(model.config.eos_token_id)
    constraint = None
    if json_schema is not None:
        constraint = json_constraint(
            tokenizer, json_schema, vocab_size=model.config.vocab_size, eos_ids=eos_ids
        )
        if stats is not None:
            stats.update(tokens=0, forced=0)
    gen_ids: list[int] = []
    prev = ""
    stopper = _StopMatcher(stop)

    def _emit(next_id: int) -> tuple[str, bool]:
        nonlocal prev
        gen_ids.append(next_id)
        if meta is not None:
            meta["completion_tokens"] = len(gen_ids)
        prev, piece = _delta_piece(tokenizer, gen_ids, prev)
        if stopper.active and piece:
            out, hit = stopper.feed(piece)
            if hit and meta is not None:
                meta["finish_reason"] = "stop"
                meta["stop_sequence"] = stopper.matched
            return out, hit
        return piece, False

    def _pick(logits: torch.Tensor) -> int:
        if constraint is None:
            return select_next_id(logits[0, -1, :], params, generator)
        next_id = constraint.pick(
            logits[0, -1, :], params, generator, remaining=max_new_tokens - len(gen_ids)
        )
        constraint.advance(next_id)
        if stats is not None:
            stats["tokens"] += 1
            stats["forced"] = constraint.forced
        return next_id

    def _finished() -> bool:
        return constraint is not None and constraint.done

    if not use_cache:
        for _ in range(max_new_tokens):
            if _cancelled():
                if meta is not None:
                    meta["finish_reason"] = "cancelled"
                return
            logits = model.forward(tokens, cache=None, logits_to_keep=1)
            next_id = _pick(logits)
            tokens = torch.cat(
                [tokens, torch.tensor([[next_id]], dtype=torch.long, device=device)],
                dim=1,
            )
            if next_id in eos_ids:
                if meta is not None:
                    meta["finish_reason"] = "stop"
                break
            out, hit = _emit(next_id)
            if out or not stopper.active:
                yield out
            if hit:
                return
            if _finished():
                if meta is not None:
                    meta["finish_reason"] = "stop"
                break
        tail = stopper.flush()
        if tail:
            yield tail
        return

    cache = model.make_cache(batch_size=1, device=device, dtype=model.dtype)

    logits = model.forward(tokens, cache=cache, logits_to_keep=1)
    next_id = _pick(logits)
    if next_id in eos_ids:
        if meta is not None:
            meta["finish_reason"] = "stop"
        return
    out, hit = _emit(next_id)
    if out or not stopper.active:
        yield out
    if hit:
        return
    if _finished():
        if meta is not None:
            meta["finish_reason"] = "stop"
        tail = stopper.flush()
        if tail:
            yield tail
        return

    remaining = max_new_tokens - 1
    # Greedy decode has no host-side decisions inside the step, so it can run
    # from a captured graph. Anything that breaks capture falls back here. A
    # schema is a host-side decision on every token, so it stays eager.
    if remaining > 0 and params.temperature <= 0.0 and constraint is None:
        decoder = GraphDecoder.create(
            model, cache, length=cache.seq_len(), budget=remaining
        )
        if decoder is not None and decoder.capture(next_id):
            try:
                while remaining > 0 and decoder.room():
                    if _cancelled():
                        if meta is not None:
                            meta["finish_reason"] = "cancelled"
                        return
                    next_id = decoder.step()
                    remaining -= 1
                    if next_id in eos_ids:
                        if meta is not None:
                            meta["finish_reason"] = "stop"
                        tail = stopper.flush()
                        if tail:
                            yield tail
                        return
                    out, hit = _emit(next_id)
                    if out or not stopper.active:
                        yield out
                    if hit:
                        return
            finally:
                decoder.release()

    for _ in range(remaining):
        if _cancelled():
            if meta is not None:
                meta["finish_reason"] = "cancelled"
            return
        step = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits = model.forward(step, cache=cache, logits_to_keep=1)
        next_id = _pick(logits)
        if next_id in eos_ids:
            if meta is not None:
                meta["finish_reason"] = "stop"
            break
        out, hit = _emit(next_id)
        if out or not stopper.active:
            yield out
        if hit:
            return
        if _finished():
            if meta is not None:
                meta["finish_reason"] = "stop"
            break
    tail = stopper.flush()
    if tail:
        yield tail


def generate(
    model: DecoderModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    use_cache: bool = True,
    apply_chat_template: bool | None = None,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    json_schema: Any = None,
    stats: dict[str, int] | None = None,
) -> Iterator[str]:
    yield from generate_greedy(
        model,
        tokenizer,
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
        stats=stats,
    )


@torch.inference_mode()
def generate_multimodal_greedy(
    model: DecoderModel,
    tokenizer: Tokenizer,
    vision_weights: dict[str, torch.Tensor],
    processor_inputs: dict[str, torch.Tensor],
    *,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> Iterator[str]:
    """Qwen image/video generation from official processor tensors."""
    if "input_ids" not in processor_inputs:
        raise ValueError("processor inputs missing ['input_ids']")

    device = model.device
    batch = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in processor_inputs.items()
    }
    input_ids = batch["input_ids"]
    if input_ids.shape[0] != 1:
        raise ValueError("multimodal greedy currently supports batch_size=1")

    embeds = model.weights["embed.weight"][input_ids]
    embeds, position_ids, rope_delta = multimodal_embeddings(
        model.config.raw,
        input_ids,
        embeds,
        vision_weights,
        pixel_values=batch.get("pixel_values"),
        pixel_values_videos=batch.get("pixel_values_videos"),
        image_grid_thw=batch.get("image_grid_thw"),
        video_grid_thw=batch.get("video_grid_thw"),
        mm_token_type_ids=batch.get("mm_token_type_ids"),
        attention_mask=batch.get("attention_mask"),
        image_sizes=batch.get("image_sizes"),
        recipe_id=model.config.recipe_id,
    )
    params = _sampling_params(temperature, top_k, top_p, seed)
    generator = make_generator(params.seed, device)
    cache = model.make_cache(batch_size=1, device=device, dtype=model.dtype)
    logits = model.forward(
        cache=cache, inputs_embeds=embeds, position_ids=position_ids, logits_to_keep=1
    )
    assert isinstance(logits, torch.Tensor)
    next_id = select_next_id(logits[0, -1], params, generator)
    eos_ids = _eos_id_set(model.config.eos_token_id)
    generated: list[int] = []
    previous = ""

    for i in range(max_new_tokens):
        if next_id in eos_ids:
            break
        previous, piece = _delta_piece(tokenizer, generated + [next_id], previous)
        generated.append(next_id)
        yield piece
        if i + 1 == max_new_tokens:
            break

        step = torch.tensor([[next_id]], dtype=torch.long, device=device)
        if rope_delta is None:
            logits = model.forward(step, cache=cache, logits_to_keep=1)
        else:
            position = torch.arange(
                cache.seq_len(), cache.seq_len() + 1, device=device, dtype=torch.long
            ).view(1, 1, 1)
            position = position.expand(3, 1, 1) + rope_delta.to(device).view(1, 1, 1)
            logits = model.forward(
                step, cache=cache, position_ids=position, logits_to_keep=1
            )
        assert isinstance(logits, torch.Tensor)
        next_id = select_next_id(logits[0, -1], params, generator)


@torch.inference_mode()
def generate_mtp_greedy(
    model: DecoderModel,
    mtp: NativeMTP,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    num_speculative_tokens: int = 3,
    add_special_tokens: bool = True,
    apply_chat_template: bool | None = None,
    enable_thinking: bool = False,
    stats: dict[str, int] | None = None,
    processor_inputs: dict[str, torch.Tensor] | None = None,
    vision_weights: dict[str, torch.Tensor] | None = None,
    cancel: Callable[[], bool] | None = None,
    meta: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Lossless greedy native-MTP decode with batched target verification."""
    if num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens must be >= 1")
    if stats is not None:
        stats.update(rounds=0, drafted=0, accepted=0)
    if max_new_tokens <= 0:
        return

    device = model.device
    rope_delta: torch.Tensor | None = None
    prime_embeddings: torch.Tensor | None = None
    if processor_inputs is None:
        text, templated = tokenizer.format_for_generate(
            prompt,
            apply_chat_template=apply_chat_template,
            enable_thinking=enable_thinking,
        )
        ids = tokenizer.encode(text, add_special_tokens=add_special_tokens and not templated)
        if not ids:
            return
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        prefill_embeddings = None
        prefill_positions = torch.arange(
            tokens.shape[1], device=device, dtype=torch.long
        )[None]
        prefill_mask = None
    else:
        if vision_weights is None:
            raise ValueError("vision_weights required with multimodal processor inputs")
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in processor_inputs.items()
        }
        tokens = batch["input_ids"]
        if tokens.shape[0] != 1:
            raise ValueError("multimodal MTP currently supports batch_size=1")
        prefill_embeddings = model.weights["embed.weight"][tokens]
        prefill_embeddings, prefill_positions, rope_delta = multimodal_embeddings(
            model.config.raw,
            tokens,
            prefill_embeddings,
            vision_weights,
            pixel_values=batch.get("pixel_values"),
            pixel_values_videos=batch.get("pixel_values_videos"),
            image_grid_thw=batch.get("image_grid_thw"),
            video_grid_thw=batch.get("video_grid_thw"),
            mm_token_type_ids=batch.get("mm_token_type_ids"),
            attention_mask=batch.get("attention_mask"),
            image_sizes=batch.get("image_sizes"),
            recipe_id=model.config.recipe_id,
        )
        prime_embeddings = prefill_embeddings[:, 1:]
        prefill_mask = batch.get("attention_mask")

    if meta is not None:
        meta.update(
            prompt_tokens=int(tokens.shape[1]),
            completion_tokens=0,
            finish_reason="length",
            stop_sequence=None,
        )
    if cancel is not None and cancel():
        if meta is not None:
            meta["finish_reason"] = "cancelled"
        return

    target_cache = model.make_cache(batch_size=1, device=device, dtype=model.dtype)
    if not hasattr(target_cache, "begin_speculative"):
        raise TypeError("MTP requires a transactional hybrid target cache")
    if prefill_embeddings is None:
        logits, target_hidden = model.forward(
            tokens,
            cache=target_cache,
            position_ids=prefill_positions,
            attention_mask=prefill_mask,
            return_hidden=True,
            logits_to_keep=1,
        )
    else:
        logits, target_hidden = model.forward(
            cache=target_cache,
            inputs_embeds=prefill_embeddings,
            position_ids=prefill_positions,
            attention_mask=prefill_mask,
            return_hidden=True,
            logits_to_keep=1,
        )
    assert isinstance(logits, torch.Tensor)
    seed = int(torch.argmax(logits[0, -1]).item())

    mtp_cache = mtp.make_cache()
    if tokens.shape[1] > 1:
        prime_positions = (
            None if prefill_positions is None else prefill_positions[..., 1:]
        )
        mtp.forward(
            tokens[:, 1:],
            target_hidden[:, :-1],
            cache=mtp_cache,
            position_ids=prime_positions,
            input_embeddings=prime_embeddings,
        )
    previous_hidden = target_hidden[:, -1:]
    eos_ids = _eos_id_set(model.config.eos_token_id)
    generated: list[int] = []
    decoded = ""

    def emit(token_id: int) -> str:
        nonlocal decoded
        generated.append(token_id)
        if meta is not None:
            meta["completion_tokens"] = len(generated)
        decoded, piece = _delta_piece(tokenizer, generated, decoded)
        return piece

    def positions(start: int, length: int) -> torch.Tensor:
        pos = torch.arange(
            start, start + length, device=device, dtype=torch.long
        )[None]
        if rope_delta is None:
            return pos
        return pos[None].expand(3, 1, -1) + rope_delta.to(device).view(1, 1, 1)

    while len(generated) < max_new_tokens:
        if cancel is not None and cancel():
            if meta is not None:
                meta["finish_reason"] = "cancelled"
            return
        if seed in eos_ids:
            if meta is not None:
                meta["finish_reason"] = "stop"
            return

        remaining = max_new_tokens - len(generated)
        if remaining == 1:
            yield emit(seed)
            return
        k = min(num_speculative_tokens, remaining - 1)
        mtp_base = mtp_cache.seq_len()
        drafts: list[int] = []
        draft_hidden = previous_hidden
        draft_input = seed
        for j in range(k):
            position = positions(target_cache.seq_len() + j, 1)
            draft_logits, draft_hidden = mtp.forward(
                torch.tensor([[draft_input]], device=device, dtype=torch.long),
                draft_hidden,
                cache=mtp_cache,
                position_ids=position,
            )
            draft_input = int(torch.argmax(draft_logits[0, -1]).item())
            drafts.append(draft_input)

        target_cache.begin_speculative()  # type: ignore[union-attr]
        target_start = target_cache.seq_len()
        verify_ids = torch.tensor(
            [[seed, *drafts]], device=device, dtype=torch.long
        )
        try:
            verify_logits, verify_hidden = model.forward(
                verify_ids,
                cache=target_cache,
                position_ids=positions(target_start, k + 1),
                return_hidden=True,
            )
        except Exception:
            target_cache.cancel_speculative()  # type: ignore[union-attr]
            raise
        assert isinstance(verify_logits, torch.Tensor)
        target_next = torch.argmax(verify_logits[0], dim=-1).tolist()
        accepted = 0
        while accepted < k and drafts[accepted] == int(target_next[accepted]):
            accepted += 1
        if stats is not None:
            stats["rounds"] += 1
            stats["drafted"] += k
            stats["accepted"] += accepted

        round_tokens = [seed, *drafts[:accepted]]
        if accepted == k:
            bonus = int(target_next[k])
            target_cache.finish_speculative()  # type: ignore[union-attr]
            # Keep the MTP KV stream aligned through the final accepted draft.
            mtp.forward(
                torch.tensor([[drafts[-1]]], device=device, dtype=torch.long),
                draft_hidden,
                cache=mtp_cache,
                position_ids=positions(target_cache.seq_len() - 1, 1),
            )
            previous_hidden = verify_hidden[:, -1:]
            seed = bonus
        else:
            replacement = int(target_next[accepted])
            target_cache.commit_speculative(1 + accepted)  # type: ignore[union-attr]
            mtp_cache.truncate(mtp_base + 1 + accepted)
            previous_hidden = verify_hidden[:, accepted : accepted + 1]
            seed = replacement

        for token_id in round_tokens:
            if token_id in eos_ids:
                if meta is not None:
                    meta["finish_reason"] = "stop"
                return
            yield emit(token_id)
            if len(generated) == max_new_tokens:
                return


@torch.inference_mode()
def generate_external_speculative_greedy(
    model: DecoderModel,
    draft_worker: ExternalDraftProposer,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    num_speculative_tokens: int = 4,
    add_special_tokens: bool = True,
    apply_chat_template: bool | None = None,
    enable_thinking: bool = False,
    stop: Sequence[str] | None = None,
    cancel: Callable[[], bool] | None = None,
    meta: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Lossless greedy speculative decode using an external draft worker (e.g. Pixel over USB).

    Pipelined prefill resets the remote draft worker concurrently with Spark target
    prefill. Each speculation round uses one ``STEP`` round-trip and verifies all
    ``k + 1`` tokens in a single batched target forward pass via transactional
    ``begin_speculative`` / ``commit_speculative`` / ``finish_speculative``.

    If the draft worker becomes unavailable (disconnect or thermal pause >= 45 C),
    generation degrades seamlessly to target-only greedy decode with exact parity.
    """
    if num_speculative_tokens < 1:
        raise ValueError("num_speculative_tokens must be >= 1")

    text, templated = tokenizer.format_for_generate(
        prompt,
        apply_chat_template=apply_chat_template,
        enable_thinking=enable_thinking,
    )
    add_bos = add_special_tokens and not templated
    ids = tokenizer.encode(text, add_special_tokens=add_bos)
    if not ids:
        raise ValueError("prompt encoded to empty token list")

    if meta is not None:
        meta.update(
            prompt_tokens=len(ids),
            completion_tokens=0,
            finish_reason="length",
            stop_sequence=None,
        )
    if stats is not None:
        stats.update(
            rounds=0,
            drafted=0,
            accepted=0,
            fallback_steps=0,
            target_prefill_ms=0.0,
            draft_reset_ms=0.0,
            draft_ms=0.0,
            verify_ms=0.0,
            rtt_ms=0.0,
        )

    def _cancelled() -> bool:
        return cancel is not None and bool(cancel())

    if max_new_tokens <= 0:
        return
    if _cancelled():
        if meta is not None:
            meta["finish_reason"] = "cancelled"
        return

    device = model.device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    eos_ids = _eos_id_set(model.config.eos_token_id)
    target_cache = model.make_cache(batch_size=1, device=device, dtype=model.dtype)
    if not hasattr(target_cache, "begin_speculative"):
        raise TypeError("external speculative decode requires a transactional target cache")

    # Pipeline draft prompt prefill concurrently with target prefill on Spark.
    draft_ready = False
    draft_reset_ms = 0.0
    reset_err: list[Exception] = []

    def _run_reset() -> None:
        nonlocal draft_ready, draft_reset_ms
        try:
            if draft_worker.is_available():
                draft_reset_ms = float(draft_worker.reset(ids))
                draft_ready = True
        except Exception as exc:
            reset_err.append(exc)
            draft_ready = False

    reset_thread = threading.Thread(target=_run_reset, daemon=True)
    reset_thread.start()

    t_pf0 = time.perf_counter()
    logits = model.forward(tokens, cache=target_cache, logits_to_keep=1)
    assert isinstance(logits, torch.Tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    target_prefill_ms = (time.perf_counter() - t_pf0) * 1000.0
    seed = int(torch.argmax(logits[0, -1]).item())

    reset_thread.join()
    if stats is not None:
        stats["target_prefill_ms"] = round(target_prefill_ms, 3)
        stats["draft_reset_ms"] = round(draft_reset_ms, 3)

    gen_ids: list[int] = []
    prev = ""
    stopper = _StopMatcher(stop)

    def _emit(next_id: int) -> tuple[str, bool]:
        nonlocal prev
        gen_ids.append(next_id)
        if meta is not None:
            meta["completion_tokens"] = len(gen_ids)
        prev, piece = _delta_piece(tokenizer, gen_ids, prev)
        if stopper.active and piece:
            out, hit = stopper.feed(piece)
            if hit and meta is not None:
                meta["finish_reason"] = "stop"
                meta["stop_sequence"] = stopper.matched
            return out, hit
        return piece, False

    # Emit first target token immediately (no extra TTFT latency from drafting).
    if seed in eos_ids:
        if meta is not None:
            meta["finish_reason"] = "stop"
        return
    out, hit = _emit(seed)
    if out or not stopper.active:
        yield out
    if hit or len(gen_ids) >= max_new_tokens:
        tail = stopper.flush()
        if tail:
            yield tail
        return

    # Draft sync state: before each STEP, keep_pos is the exact KV length to retain
    # on the draft server, and draft_inputs are the 1 or 2 tokens to feed before drafting.
    draft_keep_pos = len(ids)
    draft_inputs: list[int] = [seed]

    while len(gen_ids) < max_new_tokens:
        if _cancelled():
            if meta is not None:
                meta["finish_reason"] = "cancelled"
            return

        remaining = max_new_tokens - len(gen_ids)
        can_spec = (
            draft_ready
            and remaining >= 2
            and draft_worker.is_available()
        )

        if not can_spec:
            step = torch.tensor([[seed]], dtype=torch.long, device=device)
            logits = model.forward(step, cache=target_cache, logits_to_keep=1)
            assert isinstance(logits, torch.Tensor)
            next_id = int(torch.argmax(logits[0, -1]).item())
            if stats is not None:
                stats["fallback_steps"] += 1
            if next_id in eos_ids:
                if meta is not None:
                    meta["finish_reason"] = "stop"
                break
            out, hit = _emit(next_id)
            if out or not stopper.active:
                yield out
            if hit:
                return
            seed = next_id
            # Draft KV is now out of sync after target-only steps; stay in fallback for this request.
            draft_ready = False
            continue

        k = min(num_speculative_tokens, remaining - 1)
        try:
            drafts, d_ms, rtt_ms = draft_worker.step(draft_keep_pos, k, draft_inputs)
        except (DraftWorkerError, OSError, RuntimeError):
            draft_ready = False
            continue

        if len(drafts) != k:
            draft_ready = False
            continue

        cur_pos = target_cache.seq_len()
        target_cache.begin_speculative()  # type: ignore[union-attr]
        verify_ids = torch.tensor([[seed, *drafts]], dtype=torch.long, device=device)
        t_v0 = time.perf_counter()
        try:
            verify_logits = model.forward(verify_ids, cache=target_cache)
        except Exception:
            target_cache.cancel_speculative()  # type: ignore[union-attr]
            raise
        assert isinstance(verify_logits, torch.Tensor)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        v_ms = (time.perf_counter() - t_v0) * 1000.0

        target_next = torch.argmax(verify_logits[0], dim=-1).tolist()
        accepted = 0
        while accepted < k and drafts[accepted] == int(target_next[accepted]):
            accepted += 1

        if stats is not None:
            stats["rounds"] += 1
            stats["drafted"] += k
            stats["accepted"] += accepted
            stats["draft_ms"] = round(stats["draft_ms"] + d_ms, 3)
            stats["verify_ms"] = round(stats["verify_ms"] + v_ms, 3)
            stats["rtt_ms"] = round(stats["rtt_ms"] + rtt_ms, 3)

        if accepted == k:
            next_seed = int(target_next[k])
            target_cache.finish_speculative()  # type: ignore[union-attr]
            # Draft KV currently holds [0 .. cur_pos + k - 1] (through drafts[k - 2]);
            # next STEP feeds [drafts[k - 1], next_seed] starting at cur_pos + k.
            draft_keep_pos = cur_pos + k
            draft_inputs = [drafts[-1], next_seed]
        else:
            next_seed = int(target_next[accepted])
            target_cache.commit_speculative(1 + accepted)  # type: ignore[union-attr]
            # Draft KV already holds [0 .. cur_pos + accepted] (= prompt + seed + drafts[:accepted]);
            # next STEP truncates to cur_pos + 1 + accepted and feeds [next_seed].
            draft_keep_pos = cur_pos + 1 + accepted
            draft_inputs = [next_seed]

        new_tokens = [*drafts[:accepted], next_seed]
        for tok in new_tokens:
            if tok in eos_ids:
                if meta is not None:
                    meta["finish_reason"] = "stop"
                tail = stopper.flush()
                if tail:
                    yield tail
                return
            out, hit = _emit(tok)
            if out or not stopper.active:
                yield out
            if hit:
                return
            if len(gen_ids) >= max_new_tokens:
                break

        seed = next_seed

    tail = stopper.flush()
    if tail:
        yield tail
