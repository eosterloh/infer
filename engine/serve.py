"""HTTP model server for coding harnesses (OpenAI Chat, OpenAI Responses, Anthropic Messages).

Launch on the Spark:
    python -m engine.serve --model ~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 \\
        --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health
    HEAD /api/hello
    GET  /v1/models
    GET  /v1/models/<id>
    POST /v1/chat/completions      (OpenAI Chat Completions, streaming + non-streaming)
    POST /v1/responses             (OpenAI Responses API for Codex CLI, streaming + non-streaming)
    POST /v1/messages              (Anthropic Messages API for Claude Code, streaming + non-streaming)
    POST /v1/messages/count_tokens (Exact token count for Claude Code)
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from engine.pixel_worker import (
    DEFAULT_MAX_BATTERY_TEMP_C,
    DraftWorkerClient,
    HttpWorkerEndpoint,
    WorkerPool,
    parse_endpoint_with_serial,
    parse_helper_spec,
)
from engine.structured import SchemaError, as_grammar
from engine.tokenizer import Tokenizer
from engine.tool_parse import StreamParser, parse_model_output, render_chat_prompt
from engine.wire import (
    AnthropicMessagesStream,
    CanonicalRequest,
    ChatCompletionsStream,
    ResponsesStream,
    WireError,
    build_anthropic_messages_response,
    build_chat_completions_response,
    build_model_object,
    build_models_list,
    build_responses_response,
    parse_anthropic_messages_request,
    parse_chat_completions_request,
    parse_responses_request,
)


class InferenceBackend(Protocol):
    """Minimal generation surface consumed by the HTTP server (real Engine or test stub)."""

    tokenizer: Tokenizer
    max_context: int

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
    ) -> Iterator[str]: ...


class EngineBackend:
    """Adapter wrapping ``engine.agent_api.Engine`` for ``engine.serve``."""

    def __init__(
        self,
        engine: Any,
        *,
        mtp_draft_tokens: int = 0,
        draft_worker: DraftWorkerClient | None = None,
        draft_tokens: int = 0,
    ) -> None:
        self.engine = engine
        self.tokenizer: Tokenizer = engine.tokenizer
        self.max_context: int = int(engine.config.max_position_embeddings)
        self.mtp_draft_tokens = max(0, int(mtp_draft_tokens))
        self.draft_worker = draft_worker
        self.draft_tokens = max(0, int(draft_tokens))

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
        active_draft = None
        spec_tokens = 0
        if (
            self.draft_worker is not None
            and self.draft_tokens > 0
            and temperature <= 0.0
            and json_schema is None
            and self.draft_worker.is_available()
        ):
            active_draft = self.draft_worker
            spec_tokens = self.draft_tokens
        elif (
            self.mtp_draft_tokens > 0
            and self.engine.mtp is not None
            and temperature <= 0.0
            and json_schema is None
            and not stop
        ):
            spec_tokens = self.mtp_draft_tokens
        yield from self.engine.stream(
            prompt,
            max_new_tokens=max_new_tokens,
            add_special_tokens=add_special_tokens,
            apply_chat_template=False,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            json_schema=json_schema,
            stop=stop or None,
            cancel=cancel,
            meta=meta,
            num_speculative_tokens=spec_tokens,
            draft_worker=active_draft,
        )


@dataclass
class ServerConfig:
    """Runtime knobs for the HTTP server."""

    host: str = "127.0.0.1"
    port: int = 8000
    model_id: str = "local-model"
    model_aliases: tuple[str, ...] = ()
    api_key: str | None = None
    max_context: int | None = None
    max_tokens: int = 4096
    default_max_tokens: int = 2048
    max_queue: int = 32
    max_body_bytes: int = 32 * 1024 * 1024
    enable_thinking: bool = False
    quiet: bool = False
    worker_pool: WorkerPool | None = None
    created: int = field(default_factory=lambda: int(time.time()))

    @property
    def advertised_models(self) -> list[str]:
        seen: list[str] = [self.model_id]
        for alias in self.model_aliases:
            if alias and alias not in seen:
                seen.append(alias)
        if self.worker_pool is not None:
            for helper_id in self.worker_pool.helper_model_ids:
                if helper_id and helper_id not in seen:
                    seen.append(helper_id)
        return seen


class QueueFullError(Exception):
    """Raised when ``max_queue`` requests are already waiting for the single GPU."""


class RequestCancelledError(Exception):
    """Raised when the client disconnects before or during execution."""


class SingleGpuScheduler:
    """Strict FIFO serializer for single-GPU inference with cancellation while queued."""

    def __init__(self, max_queue: int = 32, *, poll_interval: float = 0.05) -> None:
        self.max_queue = max(1, int(max_queue))
        self._poll_interval = poll_interval
        self._cond = threading.Condition()
        self._busy = False
        self._waiters: deque[object] = deque()

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._waiters) + (1 if self._busy else 0)

    @contextmanager
    def acquire(
        self,
        *,
        cancel: Callable[[], bool] | None = None,
    ) -> Iterator[None]:
        ticket = object()
        with self._cond:
            if self._busy and len(self._waiters) >= self.max_queue:
                raise QueueFullError(f"server busy ({self.max_queue} requests queued)")
            self._waiters.append(ticket)
            try:
                while self._busy or self._waiters[0] is not ticket:
                    if cancel is not None and cancel():
                        raise RequestCancelledError("client disconnected while queued")
                    self._cond.wait(timeout=self._poll_interval)
                if cancel is not None and cancel():
                    raise RequestCancelledError("client disconnected before execution")
                self._waiters.popleft()
                self._busy = True
            except BaseException:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    self._cond.notify_all()
                raise

        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()


class ResponseStore:
    """Bounded thread-safe LRU of recent ``/v1/responses`` turns for ``previous_response_id``."""

    def __init__(self, capacity: int = 64) -> None:
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._items: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def get(self, response_id: str) -> list[dict[str, Any]] | None:
        with self._lock:
            hist = self._items.get(response_id)
            if hist is None:
                return None
            self._items.move_to_end(response_id)
            return [dict(m) for m in hist]

    def put(self, response_id: str, history: list[dict[str, Any]]) -> None:
        with self._lock:
            self._items[response_id] = [dict(m) for m in history]
            self._items.move_to_end(response_id)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)


def _socket_disconnected(sock: socket.socket) -> bool:
    """Non-blocking check whether the TCP peer closed its write half (FIN/RST)."""
    try:
        readable, _, errored = select.select([sock], [], [sock], 0.0)
        if errored:
            return True
        if readable:
            peek = sock.recv(1, socket.MSG_PEEK)
            return peek == b""
        return False
    except BlockingIOError:
        return False
    except OSError:
        return True


def _effective_max_context(backend: InferenceBackend, config: ServerConfig) -> int:
    model_ctx = int(getattr(backend, "max_context", 4096) or 4096)
    if config.max_context is None:
        return model_ctx
    return max(1, min(int(config.max_context), model_ctx))


class InferHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP/1.1 server sharing one backend and a single-GPU FIFO scheduler."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        backend: InferenceBackend,
        config: ServerConfig,
    ) -> None:
        self.backend = backend
        self.config = config
        self.max_context = _effective_max_context(backend, config)
        self.scheduler = SingleGpuScheduler(max_queue=config.max_queue)
        self.responses = ResponseStore()
        self.shutdown_event = threading.Event()
        super().__init__(server_address, InferRequestHandler)

    def shutdown(self) -> None:
        self.shutdown_event.set()
        super().shutdown()


class InferRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler for OpenAI and Anthropic compatible endpoints."""

    protocol_version = "HTTP/1.1"
    server: InferHTTPServer  # type: ignore[assignment]

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.config.quiet:
            return
        sys.stderr.write(f"[infer.serve] {self.address_string()} - {format % args}\n")

    def _clean_path(self) -> str:
        raw = urllib.parse.urlsplit(self.path).path
        stripped = raw.rstrip("/")
        return stripped or "/"

    def _is_anthropic_path(self, path: str) -> bool:
        return path.startswith("/v1/messages")

    def _check_auth(self, path: str) -> None:
        expected = self.server.config.api_key
        if not expected:
            return
        token: str | None = None
        auth_header = self.headers.get("Authorization")
        if auth_header:
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                token = parts[1].strip()
        if token is None:
            x_key = self.headers.get("x-api-key")
            if x_key:
                token = x_key.strip()
        if token is None or not hmac.compare_digest(token, expected):
            raise WireError(
                401,
                "invalid or missing API key",
                error_type="authentication_error",
                code="invalid_api_key",
            )

    def _read_body(self) -> bytes:
        limit = self.server.config.max_body_bytes
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            buf = bytearray()
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    raise WireError(400, "unexpected EOF in chunked request body")
                size_hex = line.split(b";", 1)[0].strip()
                try:
                    chunk_size = int(size_hex, 16)
                except ValueError as exc:
                    raise WireError(400, f"invalid chunk size: {exc}") from exc
                if chunk_size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if trailer in (b"", b"\r\n", b"\n"):
                            break
                    break
                if len(buf) + chunk_size > limit:
                    raise WireError(413, f"request body exceeds {limit} bytes")
                data = self.rfile.read(chunk_size)
                if len(data) != chunk_size:
                    raise WireError(400, "truncated chunked request body")
                buf.extend(data)
                crlf = self.rfile.read(2)
                if crlf not in (b"\r\n", b"\n"):
                    raise WireError(400, "malformed chunk terminator")
            return bytes(buf)

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise WireError(400, f"invalid Content-Length: {raw_len!r}") from exc
        if length < 0:
            raise WireError(400, "negative Content-Length")
        if length > limit:
            raise WireError(413, f"request body exceeds {limit} bytes")
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            raise WireError(400, "incomplete request body")
        return data

    def _read_json_body(self) -> dict[str, Any]:
        raw = self._read_body()
        if not raw:
            raise WireError(400, "empty request body")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WireError(400, f"invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise WireError(400, "JSON body must be an object")
        return parsed

    def _add_cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta",
            )
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        request_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._add_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if request_id:
            self.send_header("X-Request-Id", request_id)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_error_response(self, err: WireError, *, path: str, request_id: str) -> None:
        self.close_connection = True
        payload = err.to_anthropic_dict() if self._is_anthropic_path(path) else err.to_openai_dict()
        extra = {"Connection": "close"}
        if err.status in (429, 503):
            extra["Retry-After"] = "1"
        self._send_json(err.status, payload, request_id=request_id, extra_headers=extra)

    def _start_sse(self, *, request_id: str) -> bool:
        """Send SSE HTTP headers. Returns True when using HTTP/1.1 chunked framing."""
        chunked = self.request_version >= "HTTP/1.1"
        self.send_response(HTTPStatus.OK)
        self._add_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-Id", request_id)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        return chunked

    def _write_sse_frame(self, data: bytes, *, chunked: bool) -> None:
        if not data:
            return
        if chunked:
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
        else:
            self.wfile.write(data)
        self.wfile.flush()

    def _end_sse(self, *, chunked: bool) -> None:
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # ------------------------------------------------------------------ HTTP verbs

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._add_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        path = self._clean_path()
        if path in ("/health", "/api/hello"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self._clean_path()
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        try:
            if path == "/health":
                health_payload: dict[str, Any] = {
                    "status": "ok",
                    "model": self.server.config.model_id,
                    "max_context": self.server.max_context,
                    "max_tokens": self.server.config.max_tokens,
                    "queue_depth": self.server.scheduler.queue_depth,
                }
                if self.server.config.worker_pool is not None:
                    health_payload["workers"] = self.server.config.worker_pool.snapshot()
                self._send_json(200, health_payload, request_id=req_id)
                return

            self._check_auth(path)

            if path == "/v1/models":
                self._send_json(
                    200,
                    build_models_list(
                        self.server.config.advertised_models,
                        created=self.server.config.created,
                        max_model_len=self.server.max_context,
                    ),
                    request_id=req_id,
                )
                return

            if path.startswith("/v1/models/"):
                model_id = urllib.parse.unquote(path[len("/v1/models/") :])
                if model_id in self.server.config.advertised_models:
                    self._send_json(
                        200,
                        build_model_object(
                            model_id,
                            created=self.server.config.created,
                            max_model_len=self.server.max_context,
                        ),
                        request_id=req_id,
                    )
                    return
                raise WireError(404, f"model '{model_id}' not found", code="model_not_found")

            raise WireError(404, f"unknown endpoint: GET {path}")
        except WireError as err:
            self._send_error_response(err, path=path, request_id=req_id)

    def do_POST(self) -> None:
        path = self._clean_path()
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        try:
            self._check_auth(path)

            if path == "/v1/embeddings":
                body = self._read_json_body()
                self._handle_embeddings(body, request_id=req_id)
                return

            if path == "/v1/messages/count_tokens":
                body = self._read_json_body()
                req = parse_anthropic_messages_request(body, self.server.config.model_id)
                _, prompt_tokens, _, _ = self._prepare_prompt(req)
                self._send_json(200, {"input_tokens": prompt_tokens}, request_id=req_id)
                return

            if path == "/v1/chat/completions":
                body = self._read_json_body()
                req = parse_chat_completions_request(body, self.server.config.model_id)
                if self._should_route_helper(req.model):
                    self._handle_helper_generation(req, request_id=req_id)
                    return
                self._handle_generation(req, path=path, request_id=req_id)
                return

            if path == "/v1/responses":
                body = self._read_json_body()
                prev_id = body.get("previous_response_id")
                prev_msgs = None
                if prev_id:
                    prev_msgs = self.server.responses.get(str(prev_id))
                    if prev_msgs is None:
                        raise WireError(
                            404,
                            f"previous_response_id '{prev_id}' not found",
                            param="previous_response_id",
                            code="previous_response_not_found",
                        )
                req = parse_responses_request(
                    body,
                    self.server.config.model_id,
                    previous_messages=prev_msgs,
                )
                if self._should_route_helper(req.model):
                    self._handle_helper_generation(req, request_id=req_id)
                    return
                self._handle_generation(req, path=path, request_id=req_id)
                return

            if path == "/v1/messages":
                body = self._read_json_body()
                req = parse_anthropic_messages_request(body, self.server.config.model_id)
                if self._should_route_helper(req.model):
                    self._handle_helper_generation(req, request_id=req_id)
                    return
                self._handle_generation(req, path=path, request_id=req_id)
                return

            raise WireError(404, f"unknown endpoint: POST {path}")
        except WireError as err:
            self._send_error_response(err, path=path, request_id=req_id)
        except SchemaError as err:
            self._send_error_response(
                WireError(400, f"unsupported JSON schema: {err}"),
                path=path,
                request_id=req_id,
            )
        except QueueFullError as err:
            self._send_error_response(
                WireError(
                    503,
                    str(err),
                    error_type="overloaded_error",
                    code="server_overloaded",
                ),
                path=path,
                request_id=req_id,
            )
        except RequestCancelledError:
            self.close_connection = True
        except Exception as err:
            self._send_error_response(
                WireError(500, f"internal server error: {err}", error_type="api_error"),
                path=path,
                request_id=req_id,
            )

    # ------------------------------------------------------------ off-GPU worker offload

    def _should_route_helper(self, model_id: str) -> bool:
        pool = self.server.config.worker_pool
        return pool is not None and pool.has_helper(model_id)

    def _handle_embeddings(self, body: dict[str, Any], *, request_id: str) -> None:
        pool = self.server.config.worker_pool
        if pool is None or not pool.embedders:
            raise WireError(
                404,
                "no embedding worker configured (start engine.serve with --embed-worker)",
                code="embeddings_unavailable",
            )
        if "input" not in body:
            raise WireError(400, "'input' is required for /v1/embeddings", param="input")
        worker = pool.pick_embedder()
        if worker is None:
            raise WireError(
                503,
                "all embedding workers are thermally paused",
                error_type="overloaded_error",
                code="worker_thermal_paused",
            )
        try:
            status, payload = worker.post_json("/v1/embeddings", body)
        except Exception as err:
            raise WireError(
                503,
                f"embedding worker '{worker.name}' failed: {err}",
                error_type="overloaded_error",
                code="worker_unavailable",
            ) from err
        self._send_json(status, payload, request_id=request_id)

    def _handle_helper_generation(
        self,
        req: CanonicalRequest,
        *,
        request_id: str,
    ) -> None:
        """Route a helper-model request to an off-GPU worker, bypassing SingleGpuScheduler."""
        pool = self.server.config.worker_pool
        assert pool is not None
        worker = pool.pick_helper(req.model)
        if worker is None:
            raise WireError(
                503,
                f"helper worker '{req.model}' is thermally paused",
                error_type="overloaded_error",
                code="worker_thermal_paused",
            )

        upstream_body: dict[str, Any] = {
            "model": req.model,
            "messages": req.messages,
            "temperature": req.temperature,
            "stream": False,
        }
        if req.max_tokens is not None:
            upstream_body["max_tokens"] = min(req.max_tokens, self.server.config.max_tokens)
        else:
            upstream_body["max_tokens"] = self.server.config.default_max_tokens
        if req.top_p is not None:
            upstream_body["top_p"] = req.top_p
        if req.top_k is not None:
            upstream_body["top_k"] = req.top_k
        if req.seed is not None:
            upstream_body["seed"] = req.seed
        if req.stop:
            upstream_body["stop"] = req.stop

        try:
            status, upstream = worker.post_json("/v1/chat/completions", upstream_body)
        except Exception as err:
            raise WireError(
                503,
                f"helper worker '{worker.name}' failed: {err}",
                error_type="overloaded_error",
                code="worker_unavailable",
            ) from err
        if status >= 400:
            self._send_json(status, upstream, request_id=request_id)
            return

        choices = upstream.get("choices") or [{}]
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        text = str(msg.get("content") or "")
        finish = str(first.get("finish_reason") or "stop")
        usage = upstream.get("usage") if isinstance(upstream.get("usage"), dict) else {}
        in_toks = int(usage.get("prompt_tokens") or 0)
        out_toks = int(usage.get("completion_tokens") or 0)

        id_prefix = "toolu_" if req.api == "messages" else "call_"
        parse_tools = bool(req.tools) and req.tool_choice != "none" and not (
            isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "none"
        )
        parsed = parse_model_output(
            text,
            tools=req.tools,
            parse_tools=parse_tools,
            starts_in_think=False,
            id_prefix=id_prefix,
        )

        if not req.stream:
            if req.api == "chat_completions":
                payload = build_chat_completions_response(
                    model=req.model,
                    parsed=parsed,
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    gen_finish_reason=finish,
                )
            elif req.api == "responses":
                payload = build_responses_response(
                    req=req,
                    parsed=parsed,
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    gen_finish_reason=finish,
                )
            else:
                payload = build_anthropic_messages_response(
                    model=req.model,
                    parsed=parsed,
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    gen_finish_reason=finish,
                    stop_sequence=None,
                )
            self._send_json(200, payload, request_id=request_id)
            return

        # Streaming SSE delivery of off-GPU helper response
        chunked = self._start_sse(request_id=request_id)
        parser = StreamParser(
            tools=req.tools,
            parse_tools=parse_tools,
            starts_in_think=False,
            id_prefix=id_prefix,
        )
        emitter: ChatCompletionsStream | ResponsesStream | AnthropicMessagesStream
        if req.api == "chat_completions":
            emitter = ChatCompletionsStream(model=req.model, include_usage=req.include_usage)
        elif req.api == "responses":
            emitter = ResponsesStream(req=req)
        else:
            emitter = AnthropicMessagesStream(model=req.model, prompt_tokens=in_toks)

        for frame in emitter.start():
            self._write_sse_frame(frame, chunked=chunked)
        for ev in parser.feed(text):
            for frame in emitter.on_event(ev):
                self._write_sse_frame(frame, chunked=chunked)
        for ev in parser.finish():
            for frame in emitter.on_event(ev):
                self._write_sse_frame(frame, chunked=chunked)
        if isinstance(emitter, ChatCompletionsStream):
            end_frames = emitter.finish(
                prompt_tokens=in_toks, completion_tokens=out_toks, gen_finish_reason=finish
            )
        elif isinstance(emitter, ResponsesStream):
            end_frames, _ = emitter.finish(
                prompt_tokens=in_toks, completion_tokens=out_toks, gen_finish_reason=finish
            )
        else:
            end_frames = emitter.finish(
                completion_tokens=out_toks, gen_finish_reason=finish, stop_sequence=None
            )
        for frame in end_frames:
            self._write_sse_frame(frame, chunked=chunked)
        self._end_sse(chunked=chunked)

    # ------------------------------------------------------------ generation core

    def _prepare_prompt(self, req: CanonicalRequest) -> tuple[str, int, bool, bool]:
        thinking = (
            self.server.config.enable_thinking
            if req.enable_thinking is None
            else req.enable_thinking
        )
        if req.json_schema is not None:
            thinking = False
        prompt, add_special, opens_think = render_chat_prompt(
            self.server.backend.tokenizer,
            req.messages,
            tools=req.tools,
            tool_choice=req.tool_choice,
            enable_thinking=thinking,
        )
        ids = self.server.backend.tokenizer.encode(prompt, add_special_tokens=add_special)
        return prompt, len(ids), add_special, opens_think

    def _effective_max_tokens(self, req: CanonicalRequest, prompt_tokens: int) -> int:
        max_ctx = self.server.max_context
        if prompt_tokens >= max_ctx:
            raise WireError(
                400,
                f"prompt length ({prompt_tokens} tokens) exceeds maximum context length ({max_ctx})",
                code="context_length_exceeded",
            )
        requested = (
            req.max_tokens
            if req.max_tokens is not None
            else self.server.config.default_max_tokens
        )
        remaining = max_ctx - prompt_tokens
        return max(1, min(requested, self.server.config.max_tokens, remaining))

    def _handle_generation(
        self,
        req: CanonicalRequest,
        *,
        path: str,
        request_id: str,
    ) -> None:
        if req.json_schema is not None:
            as_grammar(req.json_schema)
        prompt, prompt_tokens, add_special, opens_think = self._prepare_prompt(req)
        max_new = self._effective_max_tokens(req, prompt_tokens)
        client_closed = False

        def is_cancelled() -> bool:
            nonlocal client_closed
            if client_closed or self.server.shutdown_event.is_set():
                return True
            if _socket_disconnected(self.connection):
                client_closed = True
                return True
            return False

        id_prefix = "toolu_" if req.api == "messages" else "call_"
        parse_tools = bool(req.tools) and req.tool_choice != "none" and not (
            isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "none"
        )

        with self.server.scheduler.acquire(cancel=is_cancelled):
            if is_cancelled():
                raise RequestCancelledError("client disconnected")

            meta: dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 0,
                "finish_reason": "stop",
                "stop_sequence": None,
            }
            stream_iter = self.server.backend.stream_prompt(
                prompt,
                add_special_tokens=add_special,
                max_new_tokens=max_new,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                seed=req.seed,
                stop=req.stop or None,
                json_schema=req.json_schema,
                cancel=is_cancelled,
                meta=meta,
            )

            if not req.stream:
                pieces: list[str] = []
                try:
                    for piece in stream_iter:
                        if is_cancelled():
                            raise RequestCancelledError("client disconnected")
                        pieces.append(piece)
                finally:
                    close = getattr(stream_iter, "close", None)
                    if callable(close):
                        close()

                if is_cancelled() or meta.get("finish_reason") == "cancelled":
                    raise RequestCancelledError("client disconnected")

                raw_text = "".join(pieces)
                parsed = parse_model_output(
                    raw_text,
                    tools=req.tools,
                    parse_tools=parse_tools,
                    starts_in_think=opens_think,
                    id_prefix=id_prefix,
                )
                in_toks = int(meta.get("prompt_tokens", prompt_tokens))
                out_toks = int(meta.get("completion_tokens", 0))
                gen_finish = str(meta.get("finish_reason", "stop"))

                if req.api == "chat_completions":
                    payload = build_chat_completions_response(
                        model=req.model,
                        parsed=parsed,
                        prompt_tokens=in_toks,
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                    )
                elif req.api == "responses":
                    payload = build_responses_response(
                        req=req,
                        parsed=parsed,
                        prompt_tokens=in_toks,
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                    )
                    if req.store:
                        hist = list(req.messages)
                        asst: dict[str, Any] = {"role": "assistant", "content": parsed.text}
                        if parsed.tool_calls:
                            asst["tool_calls"] = [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {"name": tc.name, "arguments": tc.arguments},
                                }
                                for tc in parsed.tool_calls
                            ]
                        hist.append(asst)
                        self.server.responses.put(payload["id"], hist)
                else:
                    payload = build_anthropic_messages_response(
                        model=req.model,
                        parsed=parsed,
                        prompt_tokens=in_toks,
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                        stop_sequence=meta.get("stop_sequence"),
                    )
                self._send_json(200, payload, request_id=request_id)
                return

            # Streaming SSE path
            chunked = self._start_sse(request_id=request_id)
            parser = StreamParser(
                tools=req.tools,
                parse_tools=parse_tools,
                starts_in_think=opens_think,
                id_prefix=id_prefix,
            )

            emitter: ChatCompletionsStream | ResponsesStream | AnthropicMessagesStream
            if req.api == "chat_completions":
                emitter = ChatCompletionsStream(
                    model=req.model, include_usage=req.include_usage
                )
            elif req.api == "responses":
                emitter = ResponsesStream(req=req)
            else:
                emitter = AnthropicMessagesStream(
                    model=req.model, prompt_tokens=prompt_tokens
                )

            def send_frames(frames: list[bytes]) -> bool:
                nonlocal client_closed
                for frame in frames:
                    try:
                        self._write_sse_frame(frame, chunked=chunked)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        client_closed = True
                        self.close_connection = True
                        return False
                return True

            try:
                if not send_frames(emitter.start()):
                    return

                for piece in stream_iter:
                    if is_cancelled():
                        self.close_connection = True
                        return
                    for ev in parser.feed(piece):
                        if not send_frames(emitter.on_event(ev)):
                            return

                if is_cancelled() or meta.get("finish_reason") == "cancelled":
                    self.close_connection = True
                    return

                for ev in parser.finish():
                    if not send_frames(emitter.on_event(ev)):
                        return

                in_toks = int(meta.get("prompt_tokens", prompt_tokens))
                out_toks = int(meta.get("completion_tokens", 0))
                gen_finish = str(meta.get("finish_reason", "stop"))

                if isinstance(emitter, ChatCompletionsStream):
                    end_frames = emitter.finish(
                        prompt_tokens=in_toks,
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                    )
                elif isinstance(emitter, ResponsesStream):
                    end_frames, env = emitter.finish(
                        prompt_tokens=in_toks,
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                    )
                    if req.store:
                        hist = list(req.messages) + [emitter.assistant_history_message()]
                        self.server.responses.put(env["id"], hist)
                else:
                    end_frames = emitter.finish(
                        completion_tokens=out_toks,
                        gen_finish_reason=gen_finish,
                        stop_sequence=meta.get("stop_sequence"),
                    )

                if not send_frames(end_frames):
                    return
                try:
                    self._end_sse(chunked=chunked)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
            except Exception as err:
                # Headers were already flushed as HTTP 200 SSE; emit an in-stream error event.
                err_obj = WireError(500, f"generation error: {err}", error_type="api_error")
                if req.api == "messages":
                    frame = f"event: error\ndata: {json.dumps(err_obj.to_anthropic_dict())}\n\n".encode("utf-8")
                elif req.api == "responses":
                    payload = {"type": "error", "code": "api_error", "message": err_obj.message, "param": None}
                    frame = f"event: error\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                else:
                    frame = f"data: {json.dumps(err_obj.to_openai_dict())}\n\n".encode("utf-8")
                try:
                    self._write_sse_frame(frame, chunked=chunked)
                    self._end_sse(chunked=chunked)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                self.close_connection = True
            finally:
                close = getattr(stream_iter, "close", None)
                if callable(close):
                    close()


def create_server(backend: InferenceBackend, config: ServerConfig) -> InferHTTPServer:
    """Create a bound ``InferHTTPServer`` (pass ``port=0`` for an ephemeral test port)."""
    return InferHTTPServer((config.host, config.port), backend, config)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="engine.serve",
        description="Serve an infer checkpoint over OpenAI (/v1/chat/completions, /v1/responses) and Anthropic (/v1/messages) APIs",
    )
    p.add_argument("--model", required=True, type=Path, help="Path to HF model directory")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for LAN/Tailscale)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--model-name", default=None, help="Advertised model ID (default: model directory name)")
    p.add_argument(
        "--model-alias",
        action="append",
        default=[],
        help="Extra model ID alias advertised in /v1/models (repeatable)",
    )
    p.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    p.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help="Override checkpoint torch_dtype",
    )
    p.add_argument(
        "--quant",
        default=None,
        choices=["int4", "nvfp4", "fp8", "none"],
        help="Optional on-load weight quantization (default: checkpoint native or INFER_QUANT)",
    )
    p.add_argument(
        "--api-key",
        default=None,
        help="Optional bearer / x-api-key secret (defaults to INFER_API_KEY env var when set)",
    )
    p.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Cap max prompt+output tokens (default: model max_position_embeddings)",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Hard upper cap on generated tokens per request (default: 4096)",
    )
    p.add_argument(
        "--default-max-tokens",
        type=int,
        default=2048,
        help="Default generated token limit when omitted by client (default: 2048)",
    )
    p.add_argument(
        "--max-queue",
        type=int,
        default=32,
        help="Maximum queued requests waiting for the GPU before returning 503 (default: 32)",
    )
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Default to enable_thinking=True when the request does not specify",
    )
    p.add_argument(
        "--mtp-draft-tokens",
        type=int,
        default=0,
        help="Native MTP speculative draft tokens for greedy non-stop requests (default: 0)",
    )
    p.add_argument(
        "--draft-worker",
        default=None,
        help="External pixel-draft-server endpoint host:port[@adb_serial] for speculative decode",
    )
    p.add_argument(
        "--draft-tokens",
        type=int,
        default=4,
        help="Draft tokens per round when --draft-worker is set (default: 4)",
    )
    p.add_argument(
        "--helper-worker",
        action="append",
        default=[],
        help="Off-GPU helper worker name=http://host:port[@adb_serial] (repeatable)",
    )
    p.add_argument(
        "--embed-worker",
        action="append",
        default=[],
        help="Off-GPU /v1/embeddings worker http://host:port[@adb_serial] (repeatable)",
    )
    p.add_argument(
        "--pixel-thermal-limit",
        type=float,
        default=DEFAULT_MAX_BATTERY_TEMP_C,
        help="Battery temperature ceiling (C) above which phone workers pause (default: 45.0)",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir: Path = args.model.expanduser().resolve()
    if not model_dir.is_dir():
        print(f"error: model dir not found: {model_dir}", file=sys.stderr)
        return 1

    from engine.agent_api import load_engine

    print(f"[infer.serve] loading {model_dir} ...", file=sys.stderr)
    eng = load_engine(
        model_dir,
        device=args.device,
        dtype=args.dtype,
        quant=args.quant,
    )

    draft_client: DraftWorkerClient | None = None
    if args.draft_worker:
        ep, serial = parse_endpoint_with_serial(args.draft_worker)
        draft_client = DraftWorkerClient.from_endpoint(
            ep,
            adb_serial=serial,
            max_battery_temp_c=args.pixel_thermal_limit,
        )

    helper_endpoints: list[HttpWorkerEndpoint] = []
    for raw in args.helper_worker:
        name, url, serial = parse_helper_spec(raw)
        helper_endpoints.append(
            HttpWorkerEndpoint(
                name=name,
                base_url=url,
                role="helper",
                adb_serial=serial,
                max_battery_temp_c=args.pixel_thermal_limit,
            )
        )

    embed_endpoints: list[HttpWorkerEndpoint] = []
    for idx, raw in enumerate(args.embed_worker):
        url, serial = parse_endpoint_with_serial(raw)
        embed_endpoints.append(
            HttpWorkerEndpoint(
                name=f"embed-{idx}",
                base_url=url,
                role="embed",
                adb_serial=serial,
                max_battery_temp_c=args.pixel_thermal_limit,
            )
        )

    worker_pool = (
        WorkerPool(
            helpers=helper_endpoints,
            embedders=embed_endpoints,
            draft_worker=draft_client,
        )
        if (draft_client is not None or helper_endpoints or embed_endpoints)
        else None
    )

    backend = EngineBackend(
        eng,
        mtp_draft_tokens=args.mtp_draft_tokens,
        draft_worker=draft_client,
        draft_tokens=args.draft_tokens if draft_client is not None else 0,
    )
    api_key = args.api_key if args.api_key is not None else os.environ.get("INFER_API_KEY")
    if api_key == "":
        api_key = None

    cfg = ServerConfig(
        host=args.host,
        port=args.port,
        model_id=args.model_name or model_dir.name,
        model_aliases=tuple(args.model_alias),
        api_key=api_key,
        max_context=args.max_context,
        max_tokens=args.max_tokens,
        default_max_tokens=args.default_max_tokens,
        max_queue=args.max_queue,
        enable_thinking=args.enable_thinking,
        quiet=args.quiet,
        worker_pool=worker_pool,
    )
    server = create_server(backend, cfg)

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\n[infer.serve] received signal {signum}, shutting down ...", file=sys.stderr)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except ValueError:
            pass

    auth_note = "enabled" if cfg.api_key else "disabled"
    print(
        f"[infer.serve] serving model={cfg.model_id} device={eng.model.device} "
        f"dtype={eng.model.dtype} max_context={server.max_context} "
        f"max_tokens={cfg.max_tokens} auth={auth_note}",
        file=sys.stderr,
    )
    print(
        f"[infer.serve] listening on http://{cfg.host}:{server.server_port} "
        f"(/v1/models, /v1/chat/completions, /v1/responses, /v1/messages)",
        file=sys.stderr,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
