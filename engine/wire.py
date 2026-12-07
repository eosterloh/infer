"""Wire protocol adapters for OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from engine.tool_parse import (
    ParsedOutput,
    ParsedToolCall,
    StreamEvent,
    new_call_id,
    normalize_tools,
)


class WireError(Exception):
    """Structured HTTP API error returned to clients."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }

    def to_anthropic_dict(self) -> dict[str, Any]:
        return {
            "type": "error",
            "error": {
                "type": self.error_type,
                "message": self.message,
            },
        }


@dataclass
class CanonicalRequest:
    """Protocol-independent generation request consumed by ``engine.serve``."""

    api: str  # "chat_completions" | "responses" | "messages"
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: Any = None
    custom_tool_names: set[str] = field(default_factory=set)
    max_tokens: int | None = None
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    stream: bool = False
    include_usage: bool = False
    json_schema: Any = None
    enable_thinking: bool | None = None
    instructions: str | None = None
    previous_response_id: str | None = None
    store: bool = True
    parallel_tool_calls: bool = True


def _new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:24]}"


def _parse_optional_positive_int(raw: Any, name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise WireError(400, f"'{name}' must be a positive integer", param=name)
    return raw


def _parse_temperature(raw: Any) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw < 0:
        raise WireError(400, "'temperature' must be a non-negative number", param="temperature")
    return float(raw)


def _parse_top_p(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not (0.0 < float(raw) <= 1.0):
        raise WireError(400, "'top_p' must be in (0, 1]", param="top_p")
    return float(raw)


def _parse_top_k(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise WireError(400, "'top_k' must be a non-negative integer", param="top_k")
    return raw


def _parse_stop(raw: Any, name: str = "stop") -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list) and all(isinstance(s, str) for s in raw):
        return [s for s in raw if s]
    raise WireError(400, f"'{name}' must be a string or list of strings", param=name)


def _extract_json_schema_from_format(fmt: Any) -> Any:
    if not isinstance(fmt, dict):
        return None
    ftype = fmt.get("type")
    if ftype == "json_object":
        return {"type": "object"}
    if ftype == "json_schema":
        if isinstance(fmt.get("schema"), dict):
            return fmt["schema"]
        inner = fmt.get("json_schema")
        if isinstance(inner, dict) and isinstance(inner.get("schema"), dict):
            return inner["schema"]
    return None


def sse_data(payload: Any) -> bytes:
    """Format an OpenAI Chat Completions SSE frame (no event line)."""
    if isinstance(payload, str):
        return f"data: {payload}\n\n".encode("utf-8")
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def sse_event(event_name: str, payload: dict[str, Any]) -> bytes:
    """Format a named SSE frame (OpenAI Responses & Anthropic Messages)."""
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {body}\n\n".encode("utf-8")


# ------------------------------------------------------------------ /v1/models


def build_models_list(
    model_ids: list[str],
    *,
    created: int,
    max_model_len: int,
) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            build_model_object(mid, created=created, max_model_len=max_model_len)
            for mid in model_ids
        ],
    }


def build_model_object(
    model_id: str,
    *,
    created: int,
    max_model_len: int,
) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": created,
        "owned_by": "infer",
        "root": model_id,
        "max_model_len": max_model_len,
    }


# ---------------------------------------------------------- /v1/chat/completions


def parse_chat_completions_request(
    body: dict[str, Any],
    default_model: str,
) -> CanonicalRequest:
    if not isinstance(body, dict):
        raise WireError(400, "request body must be a JSON object")
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise WireError(400, "'messages' must be a non-empty list", param="messages")
    for i, m in enumerate(raw_messages):
        if not isinstance(m, dict) or "role" not in m:
            raise WireError(400, f"messages[{i}] must be an object with 'role'", param="messages")

    max_tokens_raw = body.get("max_completion_tokens")
    if max_tokens_raw is None:
        max_tokens_raw = body.get("max_tokens")
    max_tokens = _parse_optional_positive_int(max_tokens_raw, "max_tokens")

    stream_options = body.get("stream_options")
    include_usage = bool(
        isinstance(stream_options, dict) and stream_options.get("include_usage")
    )
    tmpl_kwargs = body.get("chat_template_kwargs")
    enable_thinking: bool | None = None
    if isinstance(tmpl_kwargs, dict) and "enable_thinking" in tmpl_kwargs:
        enable_thinking = bool(tmpl_kwargs["enable_thinking"])

    return CanonicalRequest(
        api="chat_completions",
        model=str(body.get("model") or default_model),
        messages=raw_messages,
        tools=normalize_tools(body.get("tools")),
        tool_choice=body.get("tool_choice"),
        max_tokens=max_tokens,
        temperature=_parse_temperature(body.get("temperature")),
        top_p=_parse_top_p(body.get("top_p")),
        top_k=_parse_top_k(body.get("top_k")),
        seed=body.get("seed") if isinstance(body.get("seed"), int) else None,
        stop=_parse_stop(body.get("stop")),
        stream=bool(body.get("stream", False)),
        include_usage=include_usage,
        json_schema=_extract_json_schema_from_format(body.get("response_format")),
        enable_thinking=enable_thinking,
    )


def build_chat_completions_response(
    *,
    model: str,
    parsed: ParsedOutput,
    prompt_tokens: int,
    completion_tokens: int,
    gen_finish_reason: str,
    response_id: str | None = None,
    created: int | None = None,
) -> dict[str, Any]:
    cid = response_id or _new_id("chatcmpl-")
    ts = int(time.time()) if created is None else created
    has_tools = bool(parsed.tool_calls)
    finish_reason = (
        "tool_calls"
        if has_tools
        else ("length" if gen_finish_reason == "length" else "stop")
    )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": parsed.text if (parsed.text or not has_tools) else None,
    }
    if parsed.reasoning:
        message["reasoning_content"] = parsed.reasoning
    if has_tools:
        message["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_json()},
            }
            for tc in parsed.tool_calls
        ]
    return {
        "id": cid,
        "object": "chat.completion",
        "created": ts,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class ChatCompletionsStream:
    """Stateful OpenAI ``chat.completion.chunk`` SSE emitter."""

    def __init__(self, *, model: str, include_usage: bool = False) -> None:
        self.id = _new_id("chatcmpl-")
        self.created = int(time.time())
        self.model = model
        self.include_usage = include_usage
        self._sent_role = False
        self._tool_index = 0

    def _chunk(
        self,
        *,
        choices: list[dict[str, Any]],
        usage: dict[str, int] | None = None,
    ) -> bytes:
        payload: dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        }
        if usage is not None:
            payload["usage"] = usage
        return sse_data(payload)

    def start(self) -> list[bytes]:
        self._sent_role = True
        return [
            self._chunk(
                choices=[
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "logprobs": None,
                        "finish_reason": None,
                    }
                ]
            )
        ]

    def on_event(self, ev: StreamEvent) -> list[bytes]:
        frames: list[bytes] = []
        if not self._sent_role:
            frames.extend(self.start())
        if ev.kind == "text" and ev.text:
            frames.append(
                self._chunk(
                    choices=[
                        {
                            "index": 0,
                            "delta": {"content": ev.text},
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ]
                )
            )
        elif ev.kind == "reasoning" and ev.text:
            frames.append(
                self._chunk(
                    choices=[
                        {
                            "index": 0,
                            "delta": {"reasoning_content": ev.text},
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ]
                )
            )
        elif ev.kind == "tool_call" and ev.tool_call is not None:
            tc = ev.tool_call
            idx = self._tool_index
            self._tool_index += 1
            frames.append(
                self._chunk(
                    choices=[
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": idx,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {"name": tc.name, "arguments": ""},
                                    }
                                ]
                            },
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ]
                )
            )
            args_json = tc.arguments_json()
            if args_json:
                frames.append(
                    self._chunk(
                        choices=[
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "function": {"arguments": args_json},
                                        }
                                    ]
                                },
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ]
                    )
                )
        return frames

    def finish(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        gen_finish_reason: str,
    ) -> list[bytes]:
        frames: list[bytes] = []
        if not self._sent_role:
            frames.extend(self.start())
        finish_reason = (
            "tool_calls"
            if self._tool_index > 0
            else ("length" if gen_finish_reason == "length" else "stop")
        )
        frames.append(
            self._chunk(
                choices=[
                    {
                        "index": 0,
                        "delta": {},
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ]
            )
        )
        if self.include_usage:
            frames.append(
                self._chunk(
                    choices=[],
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                )
            )
        frames.append(sse_data("[DONE]"))
        return frames


# -------------------------------------------------------------- /v1/responses


def _extract_responses_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("input_text", "output_text", "text", "summary_text"):
                    parts.append(str(part.get("text", "")))
                elif "text" in part and isinstance(part["text"], str):
                    parts.append(part["text"])
        return "".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def parse_responses_request(
    body: dict[str, Any],
    default_model: str,
    *,
    previous_messages: list[dict[str, Any]] | None = None,
) -> CanonicalRequest:
    if not isinstance(body, dict):
        raise WireError(400, "request body must be a JSON object")

    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise WireError(400, "'instructions' must be a string", param="instructions")

    if previous_messages:
        messages.extend(dict(m) for m in previous_messages)
    if instructions:
        if messages and messages[0].get("role") == "system":
            messages[0] = {"role": "system", "content": instructions}
        else:
            messages.insert(0, {"role": "system", "content": instructions})

    raw_input = body.get("input")
    if raw_input is None:
        if not messages:
            raise WireError(400, "'input' is required", param="input")
    elif isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or new_call_id())
                call_obj = {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": str(item.get("name", "")),
                        "arguments": item.get("arguments", "{}"),
                    },
                }
                if messages and messages[-1].get("role") == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(call_obj)
                else:
                    messages.append(
                        {"role": "assistant", "content": "", "tool_calls": [call_obj]}
                    )
            elif itype == "function_call_output":
                call_id = str(item.get("call_id") or item.get("id") or "")
                output_text = _extract_responses_text(item.get("output"))
                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": output_text}
                )
            elif itype == "custom_tool_call":
                call_id = str(item.get("call_id") or item.get("id") or new_call_id())
                call_obj = {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": str(item.get("name", "")),
                        "arguments": {"input": str(item.get("input", ""))},
                    },
                }
                if messages and messages[-1].get("role") == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(call_obj)
                else:
                    messages.append(
                        {"role": "assistant", "content": "", "tool_calls": [call_obj]}
                    )
            elif itype == "custom_tool_call_output":
                call_id = str(item.get("call_id") or item.get("id") or "")
                output_text = _extract_responses_text(item.get("output"))
                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": output_text}
                )
            elif itype == "reasoning":
                continue
            elif itype == "message" or "role" in item:
                role = str(item.get("role", "user"))
                text = _extract_responses_text(item.get("content"))
                messages.append({"role": role, "content": text})
    else:
        raise WireError(400, "'input' must be a string or list of items", param="input")

    if not messages:
        raise WireError(400, "'input' produced no messages", param="input")

    raw_tools = body.get("tools") or []
    custom_names: set[str] = set()
    if isinstance(raw_tools, list):
        for t in raw_tools:
            if isinstance(t, dict) and t.get("type") == "custom" and t.get("name"):
                custom_names.add(str(t["name"]))

    max_tokens_raw = body.get("max_output_tokens")
    if max_tokens_raw is None:
        max_tokens_raw = body.get("max_tokens")
    max_tokens = _parse_optional_positive_int(max_tokens_raw, "max_output_tokens")

    text_cfg = body.get("text")
    json_schema = None
    if isinstance(text_cfg, dict):
        json_schema = _extract_json_schema_from_format(text_cfg.get("format"))

    return CanonicalRequest(
        api="responses",
        model=str(body.get("model") or default_model),
        messages=messages,
        tools=normalize_tools(raw_tools if isinstance(raw_tools, list) else None),
        tool_choice=body.get("tool_choice"),
        custom_tool_names=custom_names,
        max_tokens=max_tokens,
        temperature=_parse_temperature(body.get("temperature")),
        top_p=_parse_top_p(body.get("top_p")),
        top_k=_parse_top_k(body.get("top_k")),
        seed=body.get("seed") if isinstance(body.get("seed"), int) else None,
        stop=_parse_stop(body.get("stop")),
        stream=bool(body.get("stream", False)),
        json_schema=json_schema,
        instructions=instructions,
        previous_response_id=(
            str(body["previous_response_id"])
            if body.get("previous_response_id")
            else None
        ),
        store=bool(body.get("store", True)),
        parallel_tool_calls=bool(body.get("parallel_tool_calls", True)),
    )


def _responses_usage(prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    return {
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _responses_tool_item(
    tc: ParsedToolCall,
    *,
    custom_tool_names: set[str],
    status: str = "completed",
) -> dict[str, Any]:
    if tc.name in custom_tool_names:
        raw_input = (
            str(tc.arguments.get("input", ""))
            if isinstance(tc.arguments, dict) and "input" in tc.arguments
            else tc.arguments_json()
        )
        return {
            "id": _new_id("ctc_"),
            "type": "custom_tool_call",
            "status": status,
            "call_id": tc.id,
            "name": tc.name,
            "input": raw_input,
        }
    return {
        "id": _new_id("fc_"),
        "type": "function_call",
        "status": status,
        "call_id": tc.id,
        "name": tc.name,
        "arguments": tc.arguments_json(),
    }


def _responses_envelope(
    *,
    response_id: str,
    created_at: int,
    model: str,
    status: str,
    output: list[dict[str, Any]],
    output_text: str,
    usage: dict[str, Any] | None,
    incomplete_details: dict[str, str] | None,
    req: CanonicalRequest,
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": None,
        "incomplete_details": incomplete_details,
        "instructions": req.instructions,
        "max_output_tokens": req.max_tokens,
        "model": model,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": req.parallel_tool_calls,
        "previous_response_id": req.previous_response_id,
        "temperature": req.temperature,
        "top_p": 1.0 if req.top_p is None else req.top_p,
        "usage": usage,
    }


def build_responses_response(
    *,
    req: CanonicalRequest,
    parsed: ParsedOutput,
    prompt_tokens: int,
    completion_tokens: int,
    gen_finish_reason: str,
    response_id: str | None = None,
    created_at: int | None = None,
) -> dict[str, Any]:
    rid = response_id or _new_id("resp_")
    ts = int(time.time()) if created_at is None else created_at
    output: list[dict[str, Any]] = []
    if parsed.text or not parsed.tool_calls:
        output.append(
            {
                "id": _new_id("msg_"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": parsed.text,
                        "annotations": [],
                    }
                ],
            }
        )
    for tc in parsed.tool_calls:
        output.append(
            _responses_tool_item(tc, custom_tool_names=req.custom_tool_names)
        )
    incomplete = gen_finish_reason == "length" and not parsed.tool_calls
    status = "incomplete" if incomplete else "completed"
    details = {"reason": "max_output_tokens"} if incomplete else None
    return _responses_envelope(
        response_id=rid,
        created_at=ts,
        model=req.model,
        status=status,
        output=output,
        output_text=parsed.text,
        usage=_responses_usage(prompt_tokens, completion_tokens),
        incomplete_details=details,
        req=req,
    )


class ResponsesStream:
    """Stateful OpenAI Responses API SSE emitter (matches Codex CLI parser)."""

    def __init__(self, *, req: CanonicalRequest) -> None:
        self.req = req
        self.id = _new_id("resp_")
        self.created_at = int(time.time())
        self._seq = 0
        self._output: list[dict[str, Any]] = []
        self._open_msg_id: str | None = None
        self._open_msg_index: int | None = None
        self._msg_text_parts: list[str] = []
        self._all_text_parts: list[str] = []
        self._tool_calls: list[ParsedToolCall] = []

    def _emit(self, event_type: str, fields: dict[str, Any]) -> bytes:
        payload = {"type": event_type, "sequence_number": self._seq, **fields}
        self._seq += 1
        return sse_event(event_type, payload)

    def start(self) -> list[bytes]:
        env = _responses_envelope(
            response_id=self.id,
            created_at=self.created_at,
            model=self.req.model,
            status="in_progress",
            output=[],
            output_text="",
            usage=None,
            incomplete_details=None,
            req=self.req,
        )
        return [
            self._emit("response.created", {"response": env}),
            self._emit("response.in_progress", {"response": env}),
        ]

    def _ensure_message_open(self, frames: list[bytes]) -> None:
        if self._open_msg_id is not None:
            return
        msg_id = _new_id("msg_")
        idx = len(self._output)
        self._open_msg_id = msg_id
        self._open_msg_index = idx
        self._msg_text_parts = []
        frames.append(
            self._emit(
                "response.output_item.added",
                {
                    "output_index": idx,
                    "item": {
                        "id": msg_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
        )
        frames.append(
            self._emit(
                "response.content_part.added",
                {
                    "item_id": msg_id,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
        )

    def _close_message_if_open(self, frames: list[bytes]) -> None:
        if self._open_msg_id is None or self._open_msg_index is None:
            return
        msg_id = self._open_msg_id
        idx = self._open_msg_index
        full_text = "".join(self._msg_text_parts)
        part = {"type": "output_text", "text": full_text, "annotations": []}
        item = {
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part],
        }
        frames.append(
            self._emit(
                "response.output_text.done",
                {
                    "item_id": msg_id,
                    "output_index": idx,
                    "content_index": 0,
                    "text": full_text,
                },
            )
        )
        frames.append(
            self._emit(
                "response.content_part.done",
                {
                    "item_id": msg_id,
                    "output_index": idx,
                    "content_index": 0,
                    "part": part,
                },
            )
        )
        frames.append(
            self._emit(
                "response.output_item.done",
                {"output_index": idx, "item": item},
            )
        )
        self._output.append(item)
        self._open_msg_id = None
        self._open_msg_index = None
        self._msg_text_parts = []

    def on_event(self, ev: StreamEvent) -> list[bytes]:
        frames: list[bytes] = []
        if ev.kind == "text" and ev.text:
            self._ensure_message_open(frames)
            self._msg_text_parts.append(ev.text)
            self._all_text_parts.append(ev.text)
            frames.append(
                self._emit(
                    "response.output_text.delta",
                    {
                        "item_id": self._open_msg_id,
                        "output_index": self._open_msg_index,
                        "content_index": 0,
                        "delta": ev.text,
                    },
                )
            )
        elif ev.kind == "tool_call" and ev.tool_call is not None:
            self._close_message_if_open(frames)
            tc = ev.tool_call
            self._tool_calls.append(tc)
            idx = len(self._output)
            if tc.name in self.req.custom_tool_names:
                item_id = _new_id("ctc_")
                raw_input = (
                    str(tc.arguments.get("input", ""))
                    if isinstance(tc.arguments, dict) and "input" in tc.arguments
                    else tc.arguments_json()
                )
                added = {
                    "id": item_id,
                    "type": "custom_tool_call",
                    "status": "in_progress",
                    "call_id": tc.id,
                    "name": tc.name,
                    "input": "",
                }
                done_item = {**added, "status": "completed", "input": raw_input}
                frames.append(
                    self._emit(
                        "response.output_item.added",
                        {"output_index": idx, "item": added},
                    )
                )
                frames.append(
                    self._emit(
                        "response.custom_tool_call_input.delta",
                        {
                            "item_id": item_id,
                            "call_id": tc.id,
                            "output_index": idx,
                            "delta": raw_input,
                        },
                    )
                )
                frames.append(
                    self._emit(
                        "response.custom_tool_call_input.done",
                        {
                            "item_id": item_id,
                            "call_id": tc.id,
                            "output_index": idx,
                            "input": raw_input,
                        },
                    )
                )
                frames.append(
                    self._emit(
                        "response.output_item.done",
                        {"output_index": idx, "item": done_item},
                    )
                )
                self._output.append(done_item)
            else:
                item_id = _new_id("fc_")
                args_json = tc.arguments_json()
                added = {
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": "",
                }
                done_item = {**added, "status": "completed", "arguments": args_json}
                frames.append(
                    self._emit(
                        "response.output_item.added",
                        {"output_index": idx, "item": added},
                    )
                )
                frames.append(
                    self._emit(
                        "response.function_call_arguments.delta",
                        {
                            "item_id": item_id,
                            "output_index": idx,
                            "delta": args_json,
                        },
                    )
                )
                frames.append(
                    self._emit(
                        "response.function_call_arguments.done",
                        {
                            "item_id": item_id,
                            "output_index": idx,
                            "name": tc.name,
                            "arguments": args_json,
                        },
                    )
                )
                frames.append(
                    self._emit(
                        "response.output_item.done",
                        {"output_index": idx, "item": done_item},
                    )
                )
                self._output.append(done_item)
        return frames

    def finish(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        gen_finish_reason: str,
    ) -> tuple[list[bytes], dict[str, Any]]:
        frames: list[bytes] = []
        self._close_message_if_open(frames)
        if not self._output:
            self._ensure_message_open(frames)
            self._close_message_if_open(frames)

        incomplete = gen_finish_reason == "length" and not self._tool_calls
        status = "incomplete" if incomplete else "completed"
        details = {"reason": "max_output_tokens"} if incomplete else None
        full_text = "".join(self._all_text_parts)
        env = _responses_envelope(
            response_id=self.id,
            created_at=self.created_at,
            model=self.req.model,
            status=status,
            output=list(self._output),
            output_text=full_text,
            usage=_responses_usage(prompt_tokens, completion_tokens),
            incomplete_details=details,
            req=self.req,
        )
        terminal = "response.incomplete" if incomplete else "response.completed"
        frames.append(self._emit(terminal, {"response": env}))
        return frames, env

    def assistant_history_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(self._all_text_parts),
        }
        if self._tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self._tool_calls
            ]
        return msg


# --------------------------------------------------------------- /v1/messages


def _extract_anthropic_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _format_anthropic_tool_result(blk: dict[str, Any]) -> str:
    raw = blk.get("content")
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        text = "\n".join(parts)
    elif raw is None:
        text = ""
    else:
        text = json.dumps(raw, ensure_ascii=False)
    if blk.get("is_error") and not text.startswith("Error:"):
        return f"Error: {text}"
    return text


def parse_anthropic_messages_request(
    body: dict[str, Any],
    default_model: str,
) -> CanonicalRequest:
    if not isinstance(body, dict):
        raise WireError(400, "request body must be a JSON object")
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise WireError(400, "'messages' must be a non-empty list", param="messages")

    messages: list[dict[str, Any]] = []
    system_raw = body.get("system")
    if system_raw is not None:
        sys_text = _extract_anthropic_text(system_raw)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for i, m in enumerate(raw_messages):
        if not isinstance(m, dict) or "role" not in m:
            raise WireError(400, f"messages[{i}] must be an object with 'role'", param="messages")
        role = str(m["role"])
        content = m.get("content")

        if role == "system":
            text = _extract_anthropic_text(content)
            if text:
                messages.append({"role": "system", "content": text})
            continue

        if role == "user":
            if isinstance(content, list):
                user_texts: list[str] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        if user_texts:
                            messages.append({"role": "user", "content": "\n".join(user_texts)})
                            user_texts = []
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(blk.get("tool_use_id", "")),
                                "content": _format_anthropic_tool_result(blk),
                            }
                        )
                    elif isinstance(blk, dict) and blk.get("type") == "text":
                        user_texts.append(str(blk.get("text", "")))
                    elif isinstance(blk, str):
                        user_texts.append(blk)
                if user_texts:
                    messages.append({"role": "user", "content": "\n".join(user_texts)})
            else:
                messages.append({"role": "user", "content": _extract_anthropic_text(content)})
            continue

        if role == "assistant":
            if isinstance(content, list):
                text_parts: list[str] = []
                think_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, str):
                        text_parts.append(blk)
                    elif isinstance(blk, dict):
                        btype = blk.get("type")
                        if btype == "text":
                            text_parts.append(str(blk.get("text", "")))
                        elif btype == "thinking":
                            think_parts.append(str(blk.get("thinking", "")))
                        elif btype == "tool_use":
                            tool_calls.append(
                                {
                                    "id": str(blk.get("id") or new_call_id("toolu_")),
                                    "type": "function",
                                    "function": {
                                        "name": str(blk.get("name", "")),
                                        "arguments": blk.get("input")
                                        if isinstance(blk.get("input"), dict)
                                        else {},
                                    },
                                }
                            )
                entry: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
                if think_parts:
                    entry["reasoning_content"] = "".join(think_parts)
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                messages.append(entry)
            else:
                messages.append(
                    {"role": "assistant", "content": _extract_anthropic_text(content)}
                )
            continue

        messages.append({"role": role, "content": _extract_anthropic_text(content)})

    max_tokens = _parse_optional_positive_int(body.get("max_tokens"), "max_tokens")
    thinking = body.get("thinking")
    enable_thinking: bool | None = None
    if isinstance(thinking, dict):
        ttype = thinking.get("type")
        if ttype == "disabled":
            enable_thinking = False
        elif ttype == "enabled":
            enable_thinking = True

    json_schema = None
    output_cfg = body.get("output_config")
    if isinstance(output_cfg, dict):
        json_schema = _extract_json_schema_from_format(output_cfg.get("format"))

    return CanonicalRequest(
        api="messages",
        model=str(body.get("model") or default_model),
        messages=messages,
        tools=normalize_tools(body.get("tools")),
        tool_choice=body.get("tool_choice"),
        max_tokens=max_tokens,
        temperature=_parse_temperature(body.get("temperature")),
        top_p=_parse_top_p(body.get("top_p")),
        top_k=_parse_top_k(body.get("top_k")),
        stop=_parse_stop(body.get("stop_sequences"), name="stop_sequences"),
        stream=bool(body.get("stream", False)),
        json_schema=json_schema,
        enable_thinking=enable_thinking,
    )


def _anthropic_stop_reason(
    *,
    has_tools: bool,
    gen_finish_reason: str,
    stop_sequence: str | None,
) -> tuple[str, str | None]:
    if has_tools:
        return "tool_use", None
    if stop_sequence is not None:
        return "stop_sequence", stop_sequence
    if gen_finish_reason == "length":
        return "max_tokens", None
    return "end_turn", None


def build_anthropic_messages_response(
    *,
    model: str,
    parsed: ParsedOutput,
    prompt_tokens: int,
    completion_tokens: int,
    gen_finish_reason: str,
    stop_sequence: str | None = None,
    message_id: str | None = None,
) -> dict[str, Any]:
    mid = message_id or _new_id("msg_")
    blocks: list[dict[str, Any]] = []
    if parsed.reasoning:
        blocks.append({"type": "thinking", "thinking": parsed.reasoning})
    if parsed.text:
        blocks.append({"type": "text", "text": parsed.text})
    for tc in parsed.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments,
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    stop_reason, stop_seq = _anthropic_stop_reason(
        has_tools=bool(parsed.tool_calls),
        gen_finish_reason=gen_finish_reason,
        stop_sequence=stop_sequence,
    )
    return {
        "id": mid,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_seq,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


class AnthropicMessagesStream:
    """Stateful Anthropic Messages SSE emitter (Claude Code compatible)."""

    def __init__(self, *, model: str, prompt_tokens: int) -> None:
        self.id = _new_id("msg_")
        self.model = model
        self.prompt_tokens = prompt_tokens
        self._block_index = -1
        self._open_kind: str | None = None
        self._has_tools = False

    def start(self) -> list[bytes]:
        return [
            sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self.id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": self.model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": self.prompt_tokens,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                },
            ),
            sse_event("ping", {"type": "ping"}),
        ]

    def _close_open_block(self, frames: list[bytes]) -> None:
        if self._open_kind is None:
            return
        frames.append(
            sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": self._block_index},
            )
        )
        self._open_kind = None

    def on_event(self, ev: StreamEvent) -> list[bytes]:
        frames: list[bytes] = []
        if ev.kind == "reasoning" and ev.text:
            if self._open_kind != "thinking":
                self._close_open_block(frames)
                self._block_index += 1
                self._open_kind = "thinking"
                frames.append(
                    sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": self._block_index,
                            "content_block": {"type": "thinking", "thinking": ""},
                        },
                    )
                )
            frames.append(
                sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._block_index,
                        "delta": {"type": "thinking_delta", "thinking": ev.text},
                    },
                )
            )
        elif ev.kind == "text" and ev.text:
            if self._open_kind != "text":
                self._close_open_block(frames)
                self._block_index += 1
                self._open_kind = "text"
                frames.append(
                    sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": self._block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                )
            frames.append(
                sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._block_index,
                        "delta": {"type": "text_delta", "text": ev.text},
                    },
                )
            )
        elif ev.kind == "tool_call" and ev.tool_call is not None:
            tc = ev.tool_call
            self._close_open_block(frames)
            self._block_index += 1
            self._has_tools = True
            frames.append(
                sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": self._block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {},
                        },
                    },
                )
            )
            frames.append(
                sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc.arguments_json(),
                        },
                    },
                )
            )
            frames.append(
                sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": self._block_index},
                )
            )
        return frames

    def finish(
        self,
        *,
        completion_tokens: int,
        gen_finish_reason: str,
        stop_sequence: str | None = None,
    ) -> list[bytes]:
        frames: list[bytes] = []
        self._close_open_block(frames)
        stop_reason, stop_seq = _anthropic_stop_reason(
            has_tools=self._has_tools,
            gen_finish_reason=gen_finish_reason,
            stop_sequence=stop_sequence,
        )
        frames.append(
            sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_seq,
                    },
                    "usage": {"output_tokens": completion_tokens},
                },
            )
        )
        frames.append(sse_event("message_stop", {"type": "message_stop"}))
        return frames
