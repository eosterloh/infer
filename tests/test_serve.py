"""HTTP server tests: OpenAI Chat/Responses + Anthropic Messages, streaming, tools, queue, limits, cancel."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from engine.agent_api import load_engine
from engine.config import ModelConfig
from engine.serve import EngineBackend, ServerConfig, create_server
from engine.synth import random_engine_weights, write_config, write_hf_folder
from engine.tokenizer import Tokenizer
from test_tool_parse import _NEMOTRON_JINJA, _JinjaInnerTokenizer


class _ScriptedBackend:
    """Deterministic CPU backend for testing wire conformance, tools, queueing, and cancellation."""

    def __init__(
        self,
        responder: Callable[[str, dict[str, Any]], list[str]],
        *,
        max_context: int = 4096,
        template: str = _NEMOTRON_JINJA,
        delay_per_piece: float = 0.0,
    ) -> None:
        self.tokenizer = Tokenizer(_JinjaInnerTokenizer(template))
        self.max_context = max_context
        self._responder = responder
        self._delay = delay_per_piece
        self.prompts: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.active = 0
        self.max_concurrent = 0
        self.started_order: list[str] = []
        self.cancelled_count = 0
        self.pieces_emitted = 0

    def stream_prompt(
        self,
        prompt: str,
        *,
        add_special_tokens: bool,
        max_new_tokens: int,
        temperature: float,
        top_p: float | None,
        top_k: int | None,
        seed: int | None,
        stop: list[str] | None,
        json_schema: Any,
        cancel: Callable[[], bool] | None,
        meta: dict[str, Any],
    ) -> Iterator[str]:
        with self._lock:
            self.active += 1
            if self.active > self.max_concurrent:
                self.max_concurrent = self.active
            self.prompts.append(prompt)
            call_info = {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "stop": stop,
                "json_schema": json_schema,
            }
            self.calls.append(call_info)

        try:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
            meta.update(
                prompt_tokens=len(prompt_ids),
                completion_tokens=0,
                finish_reason="stop",
                stop_sequence=None,
            )
            pieces = self._responder(prompt, call_info)
            emitted = 0
            acc = ""
            for piece in pieces:
                if cancel is not None and cancel():
                    meta["finish_reason"] = "cancelled"
                    with self._lock:
                        self.cancelled_count += 1
                    return
                if self._delay > 0:
                    deadline = time.monotonic() + self._delay
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel():
                            meta["finish_reason"] = "cancelled"
                            with self._lock:
                                self.cancelled_count += 1
                            return
                        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
                if emitted >= max_new_tokens:
                    meta["finish_reason"] = "length"
                    return
                emitted += 1
                meta["completion_tokens"] = emitted
                with self._lock:
                    self.pieces_emitted += 1
                if stop:
                    acc += piece
                    hit = next((s for s in stop if s in acc), None)
                    if hit is not None:
                        idx = acc.find(hit)
                        before = acc[:idx]
                        already = len(acc) - len(piece)
                        rem = before[already:]
                        if rem:
                            yield rem
                        meta["finish_reason"] = "stop"
                        meta["stop_sequence"] = hit
                        return
                yield piece
            if len(pieces) > max_new_tokens:
                meta["finish_reason"] = "length"
        finally:
            with self._lock:
                self.active -= 1


class _RunningServer:
    def __init__(self, backend: Any, config: ServerConfig) -> None:
        self.server = create_server(backend, config)
        self.host = "127.0.0.1"
        self.port = self.server.server_port
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self._thread.join(timeout=5)
        self.server.server_close()

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8") if not isinstance(body, bytes) else body
                hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
        finally:
            conn.close()


def _parse_sse(raw: bytes) -> list[tuple[str | None, str]]:
    """Parse SSE bytes into ``[(event_name_or_none, data_str), ...]``."""
    text = raw.decode("utf-8").replace("\r\n", "\n")
    events: list[tuple[str | None, str]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        ev_name: str | None = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if data_lines:
            events.append((ev_name, "\n".join(data_lines)))
    return events


def _base_config(**overrides: Any) -> ServerConfig:
    defaults: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 0,
        "model_id": "nemotron-nano-test",
        "model_aliases": ("gpt-4o-alias",),
        "quiet": True,
    }
    defaults.update(overrides)
    return ServerConfig(**defaults)


# --------------------------------------------------------- health, models, auth


def test_models_health_and_auth() -> None:
    backend = _ScriptedBackend(lambda _p, _c: ["ok"])
    with _RunningServer(backend, _base_config(api_key="secret-token")) as srv:
        status, _, body = srv.request("GET", "/health")
        assert status == 200
        assert json.loads(body)["model"] == "nemotron-nano-test"

        status, _, _ = srv.request("HEAD", "/api/hello")
        assert status == 200

        # Missing auth -> 401 with protocol-matched error shapes.
        status, _, body = srv.request("GET", "/v1/models")
        assert status == 401
        assert json.loads(body)["error"]["code"] == "invalid_api_key"

        status, _, body = srv.request(
            "POST",
            "/v1/messages",
            {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == 401
        assert json.loads(body)["type"] == "error"
        assert json.loads(body)["error"]["type"] == "authentication_error"

        # Valid Bearer token works for OpenAI endpoints.
        status, _, body = srv.request(
            "GET", "/v1/models", headers={"Authorization": "Bearer secret-token"}
        )
        assert status == 200
        models = json.loads(body)
        assert models["object"] == "list"
        assert [m["id"] for m in models["data"]] == ["nemotron-nano-test", "gpt-4o-alias"]

        status, _, body = srv.request(
            "GET", "/v1/models/nemotron-nano-test", headers={"Authorization": "Bearer secret-token"}
        )
        assert status == 200
        assert json.loads(body)["id"] == "nemotron-nano-test"

        status, _, _ = srv.request(
            "GET", "/v1/models/does-not-exist", headers={"Authorization": "Bearer secret-token"}
        )
        assert status == 404

        # Valid x-api-key header works for Anthropic /v1/messages.
        status, _, body = srv.request(
            "POST",
            "/v1/messages",
            {"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-api-key": "secret-token"},
        )
        assert status == 200
        assert json.loads(body)["content"][0]["text"] == "ok"


# -------------------------------------------- OpenAI /v1/chat/completions


def test_chat_completions_non_streaming_and_streaming() -> None:
    backend = _ScriptedBackend(lambda _p, _c: ["Hello", ", ", "Spark!"])
    with _RunningServer(backend, _base_config()) as srv:
        # Non-streaming
        status, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "Say hi"}],
                "max_tokens": 64,
            },
        )
        assert status == 200
        resp = json.loads(body)
        assert resp["object"] == "chat.completion"
        assert resp["id"].startswith("chatcmpl-")
        assert resp["choices"][0]["message"] == {"role": "assistant", "content": "Hello, Spark!"}
        assert resp["choices"][0]["finish_reason"] == "stop"
        assert resp["usage"]["prompt_tokens"] > 0
        assert resp["usage"]["completion_tokens"] == 3
        assert resp["usage"]["total_tokens"] == (
            resp["usage"]["prompt_tokens"] + resp["usage"]["completion_tokens"]
        )

        # Streaming SSE with usage
        status, hdrs, raw = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "Say hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert status == 200
        assert "text/event-stream" in hdrs["content-type"]
        frames = _parse_sse(raw)
        assert frames[-1] == (None, "[DONE]")
        chunks = [json.loads(data) for _, data in frames[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        content = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in chunks
            if c["choices"]
        )
        assert content == "Hello, Spark!"
        finish_chunks = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        assert len(finish_chunks) == 1
        assert finish_chunks[0]["choices"][0]["finish_reason"] == "stop"
        usage_chunk = chunks[-1]
        assert usage_chunk["choices"] == []
        assert usage_chunk["usage"]["completion_tokens"] == 3


def test_chat_completions_tool_call_round_trip_streaming_and_sync() -> None:
    def responder(prompt: str, _call: dict[str, Any]) -> list[str]:
        if "<tool_response>" in prompt and "42 lines" in prompt:
            return ["The file has ", "42 lines."]
        return [
            "Let me read it.\n",
            "<tool_call>\n",
            "<function=read_file>\n",
            "<parameter=path>\nREADME.md\n</parameter>\n",
            "<parameter=limit>\n100\n</parameter>\n",
            "</function>\n",
            "</tool_call>\n",
        ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        }
    ]
    backend = _ScriptedBackend(responder)
    with _RunningServer(backend, _base_config()) as srv:
        # Turn 1 (non-streaming): model invokes read_file via Nemotron XML.
        status, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "How long is README.md?"}],
                "tools": tools,
            },
        )
        assert status == 200
        turn1 = json.loads(body)
        assert turn1["choices"][0]["finish_reason"] == "tool_calls"
        msg1 = turn1["choices"][0]["message"]
        assert msg1["content"] == "Let me read it.\n"
        assert len(msg1["tool_calls"]) == 1
        tc = msg1["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "read_file"
        assert json.loads(tc["function"]["arguments"]) == {"path": "README.md", "limit": 100}

        # Turn 2: feed OpenAI tool_calls (with JSON-string arguments) + tool result back.
        status, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [
                    {"role": "user", "content": "How long is README.md?"},
                    msg1,
                    {"role": "tool", "tool_call_id": tc["id"], "content": "42 lines"},
                ],
                "tools": tools,
            },
        )
        assert status == 200
        turn2 = json.loads(body)
        assert turn2["choices"][0]["finish_reason"] == "stop"
        assert turn2["choices"][0]["message"]["content"] == "The file has 42 lines."

        # Turn 1 via streaming SSE reconstructs the exact tool call.
        status, _, raw = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "How long is README.md?"}],
                "tools": tools,
                "stream": True,
            },
        )
        assert status == 200
        frames = _parse_sse(raw)
        assert frames[-1] == (None, "[DONE]")
        chunks = [json.loads(d) for _, d in frames[:-1]]
        tool_deltas = [
            tc_d
            for c in chunks
            for tc_d in c["choices"][0]["delta"].get("tool_calls", [])
        ]
        assert tool_deltas[0]["function"]["name"] == "read_file"
        args_str = "".join(d["function"].get("arguments", "") for d in tool_deltas)
        assert json.loads(args_str) == {"path": "README.md", "limit": 100}
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


# -------------------------------------------- OpenAI /v1/responses (Codex CLI)


def test_responses_api_streaming_tool_round_trip_and_custom_tool() -> None:
    def responder(prompt: str, _call: dict[str, Any]) -> list[str]:
        if "<tool_response>" in prompt and "PATCH_APPLIED" in prompt:
            return ["Applied patch cleanly."]
        if "apply a patch" in prompt:
            return [
                "<tool_call>\n<function=apply_patch>\n"
                "<parameter=input>\n*** Begin Patch\n*** End Patch\n</parameter>\n"
                "</function>\n</tool_call>"
            ]
        if "<tool_response>" in prompt and "hello.py" in prompt:
            return ["Found ", "hello.py."]
        return [
            "Searching.\n",
            "<tool_call>\n<function=list_files>\n",
            "<parameter=dir>\n.\n</parameter>\n",
            "</function>\n</tool_call>",
        ]

    tools = [
        {
            "type": "function",
            "name": "list_files",
            "description": "List files in a directory",
            "parameters": {
                "type": "object",
                "properties": {"dir": {"type": "string"}},
                "required": ["dir"],
            },
        },
        {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified patch",
        },
    ]

    backend = _ScriptedBackend(responder)
    with _RunningServer(backend, _base_config()) as srv:
        # Turn 1 (streaming): Codex sends instructions + input list + flat function tools.
        status, hdrs, raw = srv.request(
            "POST",
            "/v1/responses",
            {
                "model": "nemotron-nano-test",
                "instructions": "You are a coding assistant.",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "List the repo files"}],
                    }
                ],
                "tools": tools,
                "store": False,
                "stream": True,
            },
        )
        assert status == 200
        assert "text/event-stream" in hdrs["content-type"]
        frames = _parse_sse(raw)
        # Responses API must NOT emit [DONE] sentinel.
        assert all(data != "[DONE]" for _, data in frames)
        events = [(ev, json.loads(data)) for ev, data in frames]
        # Every event name matches data["type"] and sequence_number increments by 1 from 0.
        for expected_seq, (ev_name, data) in enumerate(events):
            assert ev_name == data["type"]
            assert data["sequence_number"] == expected_seq

        types = [ev for ev, _ in events]
        assert types[0] == "response.created"
        assert types[1] == "response.in_progress"
        assert "response.output_text.delta" in types
        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types
        assert types[-1] == "response.completed"

        completed = events[-1][1]["response"]
        assert completed["status"] == "completed"
        assert completed["usage"]["input_tokens"] > 0
        assert completed["usage"]["output_tokens"] > 0
        fn_items = [item for item in completed["output"] if item["type"] == "function_call"]
        assert len(fn_items) == 1
        fc = fn_items[0]
        assert fc["name"] == "list_files"
        assert json.loads(fc["arguments"]) == {"dir": "."}

        # Turn 2 (non-streaming): Codex replays function_call + function_call_output (list items).
        status, _, body = srv.request(
            "POST",
            "/v1/responses",
            {
                "model": "nemotron-nano-test",
                "instructions": "You are a coding assistant.",
                "input": [
                    {"type": "message", "role": "user", "content": "List the repo files"},
                    {
                        "type": "function_call",
                        "call_id": fc["call_id"],
                        "name": fc["name"],
                        "arguments": fc["arguments"],
                    },
                    {
                        "type": "function_call_output",
                        "call_id": fc["call_id"],
                        "output": [{"type": "input_text", "text": "hello.py\nREADME.md"}],
                    },
                ],
                "tools": tools,
                "store": True,
            },
        )
        assert status == 200
        resp2 = json.loads(body)
        assert resp2["object"] == "response"
        assert resp2["status"] == "completed"
        assert resp2["output_text"] == "Found hello.py."

        # Custom tool round trip (Codex apply_patch) using previous_response_id.
        status, _, body = srv.request(
            "POST",
            "/v1/responses",
            {
                "model": "nemotron-nano-test",
                "previous_response_id": resp2["id"],
                "input": "Please apply a patch.",
                "tools": tools,
            },
        )
        assert status == 200
        resp3 = json.loads(body)
        ctc = [i for i in resp3["output"] if i["type"] == "custom_tool_call"]
        assert len(ctc) == 1
        assert ctc[0]["name"] == "apply_patch"
        assert "*** Begin Patch" in ctc[0]["input"]

        status, _, body = srv.request(
            "POST",
            "/v1/responses",
            {
                "model": "nemotron-nano-test",
                "previous_response_id": resp3["id"],
                "input": [
                    {
                        "type": "custom_tool_call_output",
                        "call_id": ctc[0]["call_id"],
                        "output": "PATCH_APPLIED",
                    }
                ],
                "tools": tools,
            },
        )
        assert status == 200
        assert json.loads(body)["output_text"] == "Applied patch cleanly."

        # Streaming custom_tool_call emits custom_tool_call_input.delta + done.
        status, _, raw = srv.request(
            "POST",
            "/v1/responses",
            {
                "model": "nemotron-nano-test",
                "input": "Please apply a patch.",
                "tools": tools,
                "stream": True,
            },
        )
        assert status == 200
        s_types = [ev for ev, _ in _parse_sse(raw)]
        assert "response.custom_tool_call_input.delta" in s_types
        assert "response.custom_tool_call_input.done" in s_types
        assert s_types[-1] == "response.completed"

        # Unknown previous_response_id -> 404.
        status, _, body = srv.request(
            "POST",
            "/v1/responses",
            {"model": "m", "previous_response_id": "resp_missing", "input": "hi"},
        )
        assert status == 404
        assert json.loads(body)["error"]["code"] == "previous_response_not_found"


def test_responses_incomplete_when_max_output_tokens_hit() -> None:
    backend = _ScriptedBackend(lambda _p, _c: ["a", "b", "c", "d", "e"])
    with _RunningServer(backend, _base_config()) as srv:
        status, _, raw = srv.request(
            "POST",
            "/v1/responses",
            {"model": "m", "input": "Count", "max_output_tokens": 2, "stream": True},
        )
        assert status == 200
        events = [(ev, json.loads(d)) for ev, d in _parse_sse(raw)]
        assert events[-1][0] == "response.incomplete"
        assert events[-1][1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


# ------------------------------------------- Anthropic /v1/messages (Claude Code)


def test_anthropic_messages_tool_round_trip_streaming_and_count_tokens() -> None:
    def responder(prompt: str, _call: dict[str, Any]) -> list[str]:
        if "<tool_response>" in prompt and "pytest passed" in prompt:
            return ["All ", "tests passed."]
        return [
            "Running pytest.\n",
            "<tool_call>\n<function=Bash>\n",
            "<parameter=command>\npytest -q\n</parameter>\n",
            "</function>\n</tool_call>",
        ]

    anth_tools = [
        {
            "name": "Bash",
            "description": "Run a shell command",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            "cache_control": {"type": "ephemeral"},
        }
    ]
    backend = _ScriptedBackend(responder)
    with _RunningServer(backend, _base_config()) as srv:
        # Count tokens endpoint
        status, _, body = srv.request(
            "POST",
            "/v1/messages/count_tokens",
            {
                "model": "nemotron-nano-test",
                "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "Run tests"}],
                "tools": anth_tools,
            },
        )
        assert status == 200
        assert json.loads(body)["input_tokens"] > 0

        # Turn 1 (streaming) with ?beta=true, adaptive thinking, and extra Claude Code fields.
        status, hdrs, raw = srv.request(
            "POST",
            "/v1/messages?beta=true",
            {
                "model": "nemotron-nano-test",
                "max_tokens": 256,
                "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Run tests"}]},
                    {"role": "system", "content": [{"type": "text", "text": "Reminder: stay brief."}]},
                ],
                "tools": anth_tools,
                "thinking": {"type": "adaptive"},
                "context_management": {"edits": []},
                "stream": True,
            },
            headers={"anthropic-version": "2023-06-01", "anthropic-beta": "claude-code-20250219"},
        )
        assert status == 200
        assert "text/event-stream" in hdrs["content-type"]
        events = [(ev, json.loads(d)) for ev, d in _parse_sse(raw)]
        ev_names = [ev for ev, _ in events]
        assert ev_names[0] == "message_start"
        assert ev_names[-2] == "message_delta"
        assert ev_names[-1] == "message_stop"

        # Reassemble Anthropic content blocks from SSE deltas.
        blocks: dict[int, dict[str, Any]] = {}
        partial_json: dict[int, str] = {}
        for ev, payload in events:
            assert ev == payload["type"]
            if ev == "content_block_start":
                blocks[payload["index"]] = dict(payload["content_block"])
            elif ev == "content_block_delta":
                idx = payload["index"]
                delta = payload["delta"]
                if delta["type"] == "text_delta":
                    blocks[idx]["text"] += delta["text"]
                elif delta["type"] == "input_json_delta":
                    partial_json[idx] = partial_json.get(idx, "") + delta["partial_json"]
            elif ev == "content_block_stop":
                idx = payload["index"]
                if blocks[idx]["type"] == "tool_use":
                    blocks[idx]["input"] = json.loads(partial_json[idx])

        ordered_blocks = [blocks[i] for i in sorted(blocks)]
        assert ordered_blocks[0] == {"type": "text", "text": "Running pytest.\n"}
        assert ordered_blocks[1]["type"] == "tool_use"
        assert ordered_blocks[1]["id"].startswith("toolu_")
        assert ordered_blocks[1]["name"] == "Bash"
        assert ordered_blocks[1]["input"] == {"command": "pytest -q"}
        assert events[-2][1]["delta"]["stop_reason"] == "tool_use"
        assert events[-2][1]["usage"]["output_tokens"] > 0

        # Turn 2 (non-streaming): return tool_result block back to /v1/messages.
        tool_use_id = ordered_blocks[1]["id"]
        status, _, body = srv.request(
            "POST",
            "/v1/messages",
            {
                "model": "nemotron-nano-test",
                "max_tokens": 256,
                "messages": [
                    {"role": "user", "content": "Run tests"},
                    {"role": "assistant", "content": ordered_blocks},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": "pytest passed (12 tests)",
                            }
                        ],
                    },
                ],
                "tools": anth_tools,
            },
        )
        assert status == 200
        resp2 = json.loads(body)
        assert resp2["type"] == "message"
        assert resp2["role"] == "assistant"
        assert resp2["stop_reason"] == "end_turn"
        assert resp2["content"] == [{"type": "text", "text": "All tests passed."}]


def test_anthropic_stop_sequences() -> None:
    backend = _ScriptedBackend(lambda _p, _c: ["alpha", "STOP", "omega"])
    with _RunningServer(backend, _base_config()) as srv:
        status, _, body = srv.request(
            "POST",
            "/v1/messages",
            {
                "model": "m",
                "max_tokens": 32,
                "stop_sequences": ["STOP"],
                "messages": [{"role": "user", "content": "go"}],
            },
        )
        assert status == 200
        resp = json.loads(body)
        assert resp["content"] == [{"type": "text", "text": "alpha"}]
        assert resp["stop_reason"] == "stop_sequence"
        assert resp["stop_sequence"] == "STOP"


def test_anthropic_streaming_thinking_and_parallel_tool_use() -> None:
    raw_chunks = [
        "plan first",
        "</think>\n",
        "Running two tools.\n",
        "<tool_call>\n<function=t1>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=t2>\n</function>\n</tool_call>",
    ]
    tools = [
        {"name": "t1", "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        {"name": "t2", "input_schema": {"type": "object", "properties": {}}},
    ]
    backend = _ScriptedBackend(lambda _p, _c: raw_chunks)
    with _RunningServer(backend, _base_config(enable_thinking=True)) as srv:
        status, _, raw = srv.request(
            "POST",
            "/v1/messages",
            {
                "model": "m",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "do both"}],
                "tools": tools,
                "stream": True,
            },
        )
        assert status == 200
        events = [(ev, json.loads(d)) for ev, d in _parse_sse(raw)]
        starts = [p for ev, p in events if ev == "content_block_start"]
        stops = [p for ev, p in events if ev == "content_block_stop"]
        assert [s["index"] for s in starts] == [0, 1, 2, 3]
        assert [s["index"] for s in stops] == [0, 1, 2, 3]
        assert [s["content_block"]["type"] for s in starts] == [
            "thinking",
            "text",
            "tool_use",
            "tool_use",
        ]
        json_deltas = [
            (p["index"], p["delta"]["partial_json"])
            for ev, p in events
            if ev == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
        ]
        assert json.loads(json_deltas[0][1]) == {"x": 1}
        assert json.loads(json_deltas[1][1]) == {}


def test_bad_requests_and_cli_parser() -> None:
    from engine.serve import build_parser

    args = build_parser().parse_args(
        [
            "--model",
            "/tmp/m",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--max-context",
            "8192",
            "--api-key-file",
            "/tmp/key",
            "--cuda-graph",
        ]
    )
    assert args.host == "0.0.0.0"
    assert args.port == 8080
    assert args.max_context == 8192
    assert args.api_key_file == Path("/tmp/key")
    assert args.cuda_graph is True

    backend = _ScriptedBackend(lambda _p, _c: ["ok"])
    with _RunningServer(backend, _base_config()) as srv:
        st, _, _ = srv.request("POST", "/v1/chat/completions", b"not-json")
        assert st == 400
        st, _, _ = srv.request("POST", "/v1/chat/completions", {"model": "m", "messages": []})
        assert st == 400
        st, _, _ = srv.request("POST", "/v1/responses", {"model": "m"})
        assert st == 400
        st, _, _ = srv.request("POST", "/v1/messages", {"model": "m", "messages": []})
        assert st == 400


def test_resolve_api_key_file_and_precedence(tmp_path: Path) -> None:
    from engine.serve import resolve_api_key

    key_file = tmp_path / "api_key"
    key_file.write_text("file-secret-123\n", encoding="utf-8")

    assert resolve_api_key("cli-key", key_file, env={"INFER_API_KEY": "env-key"}) == "cli-key"
    assert resolve_api_key(None, key_file, env={"INFER_API_KEY": "env-key"}) == "file-secret-123"
    assert resolve_api_key(None, None, env={"INFER_API_KEY": "env-key", "INFER_API_KEY_FILE": str(key_file)}) == "env-key"
    assert resolve_api_key(None, None, env={"INFER_API_KEY_FILE": str(key_file)}) == "file-secret-123"
    assert resolve_api_key(None, None, env={}) is None

    empty_file = tmp_path / "empty_key"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_api_key(None, empty_file, env={})
    with pytest.raises(FileNotFoundError):
        resolve_api_key(None, tmp_path / "missing_key", env={})


def test_nemotron_empty_think_leading_newline_before_tool_call() -> None:
    # Nemotron with enable_thinking=False closes <think></think> in the prompt and
    # often starts a tool-only turn with "\n<tool_call>...". Content should stay clean.
    backend = _ScriptedBackend(
        lambda _p, _c: [
            "\n",
            "<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>\n",
        ]
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    with _RunningServer(backend, _base_config()) as srv:
        st, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "read README.md"}],
                "tools": tools,
            },
        )
        assert st == 200
        resp = json.loads(body)
        assert resp["choices"][0]["finish_reason"] == "tool_calls"
        assert resp["choices"][0]["message"]["content"] is None
        assert resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"

        # Streaming should not emit a stray "\n" content delta before the tool call.
        st, _, raw = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nemotron-nano-test",
                "messages": [{"role": "user", "content": "read README.md"}],
                "tools": tools,
                "stream": True,
            },
        )
        assert st == 200
        chunks = [json.loads(d) for _, d in _parse_sse(raw)[:-1]]
        emitted_content = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
        )
        assert emitted_content == ""


# ------------------------------ queueing, limits, chunked body, cancellation


def test_single_gpu_serialization_and_queue_overflow() -> None:
    gate = threading.Event()

    def responder(prompt: str, _call: dict[str, Any]) -> list[str]:
        if "HOLD" in prompt:
            gate.wait(timeout=5)
        return ["done"]

    backend = _ScriptedBackend(responder, delay_per_piece=0.05)
    with _RunningServer(backend, _base_config(max_queue=1)) as srv:
        results: dict[str, int] = {}

        def run_req(tag: str, text: str) -> None:
            st, _, _ = srv.request(
                "POST",
                "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": text}]},
            )
            results[tag] = st

        t1 = threading.Thread(target=run_req, args=("r1", "HOLD"))
        t1.start()
        # Wait until r1 is actively on the GPU.
        deadline = time.monotonic() + 3
        while backend.active < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert backend.active == 1

        # r2 takes the single queue slot (max_queue=1).
        t2 = threading.Thread(target=run_req, args=("r2", "second"))
        t2.start()
        deadline = time.monotonic() + 3
        while srv.server.scheduler.queue_depth < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        # r3 overflows max_queue=1 and immediately receives 503 + Retry-After.
        st3, hdrs3, _ = srv.request(
            "POST",
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "third"}]},
        )
        assert st3 == 503
        assert hdrs3.get("retry-after") == "1"

        gate.set()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert results == {"r1": 200, "r2": 200}
        assert backend.max_concurrent == 1


def test_context_limit_token_clamping_and_chunked_request_body() -> None:
    backend = _ScriptedBackend(lambda _p, _c: ["x"] * 50, max_context=120)
    with _RunningServer(backend, _base_config(max_context=100, max_tokens=20)) as srv:
        # Oversized prompt rejected with 400 context_length_exceeded before generation.
        status, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "A" * 200}]},
        )
        assert status == 400
        assert json.loads(body)["error"]["code"] == "context_length_exceeded"
        assert len(backend.calls) == 0

        # Valid prompt with huge max_tokens is clamped to min(server.max_tokens, remaining).
        status, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 99999,
            },
        )
        assert status == 200
        assert backend.calls[-1]["max_new_tokens"] <= 20

        # Incoming Transfer-Encoding: chunked POST body works.
        payload = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
            + f"{len(payload):x}\r\n".encode()
            + payload
            + b"\r\n0\r\n\r\n"
        )
        with socket.create_connection((srv.host, srv.port), timeout=5) as s:
            s.sendall(raw_req)
            chunks = []
            while True:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
        raw_resp = b"".join(chunks)
        assert raw_resp.startswith(b"HTTP/1.1 200 OK")


def test_client_disconnect_cancels_streaming_and_queued_requests() -> None:
    backend = _ScriptedBackend(lambda _p, _c: [f"tok{i} " for i in range(100)], delay_per_piece=0.05)
    with _RunningServer(backend, _base_config()) as srv:
        payload = json.dumps(
            {
                "model": "m",
                "messages": [{"role": "user", "content": "stream long"}],
                "stream": True,
            }
        ).encode()
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode()
            + b"\r\n"
            + payload
        )

        # Open streaming request, read initial chunk, then drop TCP connection.
        s1 = socket.create_connection((srv.host, srv.port), timeout=5)
        s1.sendall(raw_req)
        first = s1.recv(4096)
        assert b"200 OK" in first

        # Queue a second request behind s1, then drop it BEFORE it reaches the GPU.
        s2 = socket.create_connection((srv.host, srv.port), timeout=5)
        s2.sendall(raw_req)
        deadline = time.monotonic() + 3
        while srv.server.scheduler.queue_depth < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        s2.close()
        # Wait for queued waiter to notice disconnect and leave the queue.
        deadline = time.monotonic() + 3
        while srv.server.scheduler.queue_depth > 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        # Now close active streaming client s1.
        s1.close()
        deadline = time.monotonic() + 3
        while srv.server.scheduler.queue_depth > 0 and time.monotonic() < deadline:
            time.sleep(0.01)

        assert srv.server.scheduler.queue_depth == 0
        assert backend.cancelled_count >= 1
        # Generation aborted early (well under 100 tokens) and queued s2 never ran.
        assert backend.pieces_emitted < 50
        assert len(backend.calls) == 1

        # Next request succeeds immediately after cancellation.
        st, _, _ = srv.request(
            "POST",
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "quick"}], "max_tokens": 2},
        )
        assert st == 200


# --------------------------- end-to-end CPU test with real tiny synthetic Llama


def test_real_tiny_llama_engine_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFER_MEM_FLOOR_GB", "0")
    raw_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 256,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
        "hidden_act": "silu",
    }
    folder = write_config(tmp_path / "tiny-llama", raw_cfg)
    cfg = ModelConfig.from_pretrained(folder)
    weights = random_engine_weights(cfg, seed=0)
    write_hf_folder(folder, cfg, weights)

    eng = load_engine(folder, device="cpu", dtype="float32")
    backend = EngineBackend(eng)
    with _RunningServer(backend, _base_config(model_id="tiny-llama", max_tokens=16)) as srv:
        # 1. /v1/models
        st, _, body = srv.request("GET", "/v1/models")
        assert st == 200
        assert json.loads(body)["data"][0]["id"] == "tiny-llama"

        # 2. /v1/chat/completions with structured JSON schema constraint
        st, _, body = srv.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "tiny-llama",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 12,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ping",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                        },
                    },
                },
            },
        )
        assert st == 200
        chat_resp = json.loads(body)
        parsed_json = json.loads(chat_resp["choices"][0]["message"]["content"])
        assert isinstance(parsed_json["ok"], bool)
        assert chat_resp["usage"]["prompt_tokens"] > 0
        assert chat_resp["usage"]["completion_tokens"] > 0

        # 3. /v1/responses streaming
        st, _, raw = srv.request(
            "POST",
            "/v1/responses",
            {"model": "tiny-llama", "input": "hi", "max_output_tokens": 4, "stream": True},
        )
        assert st == 200
        ev_types = [ev for ev, _ in _parse_sse(raw)]
        assert ev_types[0] == "response.created"
        assert ev_types[-1] in ("response.completed", "response.incomplete")

        # 4. /v1/messages streaming
        st, _, raw = srv.request(
            "POST",
            "/v1/messages",
            {
                "model": "tiny-llama",
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        assert st == 200
        ev_types = [ev for ev, _ in _parse_sse(raw)]
        assert ev_types[0] == "message_start"
        assert ev_types[-1] == "message_stop"

    # Direct check of generate_greedy cancel + meta + stop on the real Engine.
    meta: dict[str, Any] = {}
    step_count = 0

    def cancel_after_two() -> bool:
        return step_count >= 2

    out_pieces: list[str] = []
    for piece in eng.stream(
        "hi",
        max_new_tokens=16,
        apply_chat_template=False,
        cancel=cancel_after_two,
        meta=meta,
    ):
        step_count += 1
        out_pieces.append(piece)
    assert meta["finish_reason"] == "cancelled"
    assert meta["completion_tokens"] == 2
    assert meta["prompt_tokens"] > 0
