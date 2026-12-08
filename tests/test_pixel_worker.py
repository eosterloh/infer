"""Tests for Pixel USB workers: protocol, thermal guard, speculative parity, and serve offload."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch

from engine.config import ModelConfig
from engine.generate import generate_external_speculative_greedy, generate_greedy
from engine.model import DecoderModel
from engine.pixel_worker import (
    DraftWorkerClient,
    DraftWorkerError,
    HttpWorkerEndpoint,
    ThermalGuard,
    WorkerPool,
    parse_adb_devices,
    parse_dumpsys_battery,
    parse_endpoint_with_serial,
    parse_helper_spec,
)
from engine.serve import ServerConfig, create_server
from engine.synth import random_engine_weights, write_config


class _SimpleTokenizer:
    """Minimal byte/token-id tokenizer for deterministic synthetic decoder tests."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self._pieces = [f"t{i} " for i in range(vocab_size)]

    def has_chat_template(self) -> bool:
        return False

    def format_for_generate(
        self,
        prompt: str,
        *,
        apply_chat_template: bool | None = None,
        enable_thinking: bool = False,
    ) -> tuple[str, bool]:
        return prompt, False

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [(ord(ch) % (self.vocab_size - 2)) + 1 for ch in text]
        return ids or [1]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._pieces[int(i) % self.vocab_size] for i in ids)


def _dense_model(tmp_path: Path, *, seed: int = 7, eos_id: int | None = None) -> tuple[DecoderModel, _SimpleTokenizer]:
    torch.manual_seed(seed)
    raw = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    if eos_id is not None:
        raw["eos_token_id"] = eos_id
    cfg = ModelConfig.from_pretrained(write_config(tmp_path, raw))
    weights = random_engine_weights(cfg)
    return DecoderModel(cfg, weights), _SimpleTokenizer(64)


def _hybrid_gdn_model(tmp_path: Path, *, seed: int = 11) -> tuple[DecoderModel, _SimpleTokenizer]:
    torch.manual_seed(seed)
    raw = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5",
        "vocab_size": 48,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "attn_output_gate": True,
        "partial_rotary_factor": 0.5,
    }
    cfg = ModelConfig.from_pretrained(write_config(tmp_path, raw))
    weights = random_engine_weights(cfg)
    return DecoderModel(cfg, weights), _SimpleTokenizer(48)


class _ScriptedDraftProposer:
    """In-process draft proposer exercising exact KV keep_pos invariants."""

    def __init__(
        self,
        oracle_tokens: list[int],
        *,
        mode: str = "perfect",  # "perfect" | "half" | "wrong" | "overheat_after_1"
        vocab_size: int = 64,
    ) -> None:
        self.oracle = oracle_tokens
        self.mode = mode
        self.vocab_size = vocab_size
        self.history: list[int] = []
        self.steps = 0
        self.available = True
        self.prompt_len = 0

    def is_available(self) -> bool:
        return self.available

    def reset(self, prompt_ids: Sequence[int]) -> float:
        self.history = list(prompt_ids)
        self.prompt_len = len(prompt_ids)
        return 0.4

    def step(self, keep_pos: int, k: int, input_ids: Sequence[int]) -> tuple[list[int], float, float]:
        assert 0 <= keep_pos <= len(self.history), f"bad keep_pos={keep_pos} vs {len(self.history)}"
        self.history = self.history[:keep_pos]
        self.history.extend(int(t) for t in input_ids)
        self.steps += 1
        if self.mode == "overheat_after_1" and self.steps > 1:
            self.available = False
            raise DraftWorkerError("simulated thermal pause")

        gen_offset = len(self.history) - self.prompt_len  # number of generated tokens already in history
        drafts: list[int] = []
        for j in range(k):
            idx = gen_offset + j
            true_tok = self.oracle[idx] if idx < len(self.oracle) else 1
            if self.mode == "perfect":
                tok = true_tok
            elif self.mode == "half":
                tok = true_tok if j < max(1, k // 2) else (true_tok + 7) % self.vocab_size
            elif self.mode == "overheat_after_1":
                tok = true_tok
            else:
                tok = (true_tok + 13) % self.vocab_size
            drafts.append(tok)
            if j < k - 1:
                self.history.append(tok)
        return drafts, 1.2, 1.8


# ------------------------------------------------------------------ unit tests


def test_parse_adb_devices_and_battery() -> None:
    sample = """
List of devices attached
47131FDAQ002VQ         unauthorized usb:6-1 transport_id:1
67090DLDV001P4         device usb:3-1 product:komodo model:Pixel_11_Pro_XL device:komodo transport_id:2
ABCDEF1234             no permissions (missing udev rules?); see [http://developer.android.com/tools/device.html] usb:2-1 transport_id:3
"""
    devs = parse_adb_devices(sample)
    assert len(devs) == 3
    assert devs[0].serial == "47131FDAQ002VQ" and devs[0].state == "unauthorized" and not devs[0].ready
    assert devs[1].serial == "67090DLDV001P4" and devs[1].ready and devs[1].model == "Pixel_11_Pro_XL"
    assert devs[2].state == "no permissions" and not devs[2].ready

    batt = """
Current Battery Service state:
  AC powered: false
  USB powered: true
  level: 84
  scale: 100
  temperature: 347
"""
    temp_c, level = parse_dumpsys_battery(batt)
    assert temp_c == pytest.approx(34.7)
    assert level == 84


def test_parse_cli_worker_specs() -> None:
    assert parse_helper_spec("pixel-fast=http://127.0.0.1:18081") == (
        "pixel-fast",
        "http://127.0.0.1:18081",
        None,
    )
    assert parse_helper_spec("pixel-fast=http://127.0.0.1:18081@47131FDAQ002VQ") == (
        "pixel-fast",
        "http://127.0.0.1:18081",
        "47131FDAQ002VQ",
    )
    assert parse_endpoint_with_serial("127.0.0.1:50060@47131FDAQ002VQ") == (
        "127.0.0.1:50060",
        "47131FDAQ002VQ",
    )


def test_thermal_guard_hysteresis() -> None:
    overheated: list[float] = []
    guard = ThermalGuard(max_temp_c=45.0, resume_temp_c=41.0, on_overheat=overheated.append)
    assert guard.update(36.0) is True
    assert guard.update(44.9) is True
    assert guard.update(45.0) is False
    assert overheated == [45.0]
    assert guard.pause_count == 1
    # Hysteresis: still paused at 42.5 C
    assert guard.update(42.5) is False
    # Resumes once cooled to <= 41.0 C
    assert guard.update(40.8) is True
    assert guard.is_safe is True


def test_draft_worker_client_tcp_protocol_and_thermal_pause() -> None:
    """Verify DraftWorkerClient line protocol, reconnect, and inline batt_mc thermal guard."""
    batt_mc = [34200]
    received: list[str] = []

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    stop_ev = threading.Event()

    def _serve() -> None:
        srv.settimeout(0.2)
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                rfile = conn.makefile("rb")
                for raw in rfile:
                    line = raw.decode("ascii").strip()
                    received.append(line)
                    parts = line.split()
                    if parts[0] == "PING":
                        conn.sendall(f"PONG {batt_mc[0]}\n".encode("ascii"))
                    elif parts[0] == "HEALTH":
                        conn.sendall(
                            f"OK model=mock.gguf vocab=64 n_ctx=1024 threads=4 batt_mc={batt_mc[0]} kv_pos=0\n".encode(
                                "ascii"
                            )
                        )
                    elif parts[0] == "RESET":
                        conn.sendall(f"OK {len(parts) - 1} 350 {batt_mc[0]}\n".encode("ascii"))
                    elif parts[0] == "STEP":
                        k = int(parts[2])
                        drafts = " ".join(str(10 + j) for j in range(k))
                        conn.sendall(f"DRAFTS 900 {batt_mc[0]} {drafts}\n".encode("ascii"))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    client = DraftWorkerClient("127.0.0.1", port, max_battery_temp_c=45.0)
    try:
        rtt = client.ping()
        assert rtt >= 0.0
        health = client.health()
        assert health["model"] == "mock.gguf"
        assert health["thermal"]["last_temp_c"] == pytest.approx(34.2)

        reset_ms = client.reset([1, 2, 3, 4])
        assert reset_ms == pytest.approx(0.35)
        drafts, d_ms, step_rtt = client.step(4, 3, [5])
        assert drafts == [10, 11, 12]
        assert d_ms == pytest.approx(0.9)
        assert step_rtt >= 0.0
        assert client.is_available() is True

        # Push battery temperature above 45 C -> next response pauses worker
        batt_mc[0] = 45600
        client.step(6, 2, [7])
        assert client.is_available() is False
        with pytest.raises(DraftWorkerError):
            client.step(8, 2, [9])
    finally:
        client.close()
        stop_ev.set()
        srv.close()
        t.join(timeout=2.0)


@pytest.mark.parametrize("mode", ["perfect", "half", "wrong", "overheat_after_1"])
def test_external_speculative_dense_lossless_parity(tmp_path: Path, mode: str) -> None:
    model, tok = _dense_model(tmp_path, seed=19)
    prompt = "hello spark"
    baseline = "".join(generate_greedy(model, tok, prompt, max_new_tokens=20))

    # Extract exact oracle token IDs from baseline
    oracle_ids = [int(piece[1:]) for piece in baseline.split()]
    assert len(oracle_ids) == 20

    proposer = _ScriptedDraftProposer(oracle_ids, mode=mode, vocab_size=64)
    stats: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    spec = "".join(
        generate_external_speculative_greedy(
            model,
            proposer,
            tok,
            prompt,
            max_new_tokens=20,
            num_speculative_tokens=4,
            stats=stats,
            meta=meta,
        )
    )
    assert spec == baseline
    assert meta["completion_tokens"] == 20
    assert meta["finish_reason"] == "length"
    if mode == "perfect":
        assert stats["accepted"] == stats["drafted"] and stats["drafted"] > 0
    elif mode == "wrong":
        assert stats["accepted"] == 0
    elif mode == "overheat_after_1":
        assert stats["fallback_steps"] > 0


def test_external_speculative_hybrid_gdn_lossless_parity(tmp_path: Path) -> None:
    model, tok = _hybrid_gdn_model(tmp_path, seed=23)
    prompt = "hybrid"
    baseline = "".join(generate_greedy(model, tok, prompt, max_new_tokens=16))
    oracle_ids = [int(piece[1:]) for piece in baseline.split()]

    for mode in ("perfect", "half", "wrong"):
        proposer = _ScriptedDraftProposer(oracle_ids, mode=mode, vocab_size=48)
        spec = "".join(
            generate_external_speculative_greedy(
                model,
                proposer,
                tok,
                prompt,
                max_new_tokens=16,
                num_speculative_tokens=3,
            )
        )
        assert spec == baseline


def test_external_speculative_eos_and_stop(tmp_path: Path) -> None:
    model, tok = _dense_model(tmp_path, seed=31)
    baseline = "".join(generate_greedy(model, tok, "stop test", max_new_tokens=15))
    oracle_ids = [int(piece[1:]) for piece in baseline.split()]

    # Test stop sequence truncation parity
    stop_seq = f"t{oracle_ids[6]} "
    base_stop_meta: dict[str, Any] = {}
    base_stop = "".join(
        generate_greedy(model, tok, "stop test", max_new_tokens=15, stop=[stop_seq], meta=base_stop_meta)
    )
    spec_stop_meta: dict[str, Any] = {}
    spec_stop = "".join(
        generate_external_speculative_greedy(
            model,
            _ScriptedDraftProposer(oracle_ids, mode="perfect", vocab_size=64),
            tok,
            "stop test",
            max_new_tokens=15,
            num_speculative_tokens=4,
            stop=[stop_seq],
            meta=spec_stop_meta,
        )
    )
    assert spec_stop == base_stop
    assert spec_stop_meta["finish_reason"] == "stop"
    assert spec_stop_meta["stop_sequence"] == stop_seq

    # Test EOS inside accepted draft tokens
    eos_tok = oracle_ids[5]
    model_eos, tok_eos = _dense_model(tmp_path / "eos", seed=31, eos_id=eos_tok)
    base_eos = "".join(generate_greedy(model_eos, tok_eos, "stop test", max_new_tokens=15))
    spec_eos_meta: dict[str, Any] = {}
    spec_eos = "".join(
        generate_external_speculative_greedy(
            model_eos,
            _ScriptedDraftProposer(oracle_ids, mode="perfect", vocab_size=64),
            tok_eos,
            "stop test",
            max_new_tokens=15,
            num_speculative_tokens=4,
            meta=spec_eos_meta,
        )
    )
    assert spec_eos == base_eos
    assert spec_eos_meta["finish_reason"] == "stop"


# ------------------------------------------------------------------ engine.serve offload tests


class _MockWorkerHTTP(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/embeddings":
            inp = req.get("input", "")
            items = inp if isinstance(inp, list) else [inp]
            payload = {
                "object": "list",
                "model": req.get("model", "nomic-embed-text"),
                "data": [
                    {"object": "embedding", "index": i, "embedding": [0.1 * (i + 1), 0.2, 0.3]}
                    for i in range(len(items))
                ],
                "usage": {"prompt_tokens": len(items) * 3, "total_tokens": len(items) * 3},
            }
        else:
            payload = {
                "id": "chatcmpl-pixel",
                "object": "chat.completion",
                "model": req.get("model", "pixel-fast"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "offloaded-to-pixel"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _BlockingGpuBackend:
    """Primary GPU backend that blocks on an Event so we prove workers bypass the GPU lock."""

    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        self.tokenizer = _SimpleTokenizer(64)
        self.max_context = 2048
        self.started = started
        self.release = release

    def stream_prompt(self, prompt: str, *, meta: dict[str, Any], **kwargs: Any) -> Iterator[str]:
        self.started.set()
        self.release.wait(timeout=5.0)
        meta["completion_tokens"] = 2
        meta["finish_reason"] = "stop"
        yield "spark-gpu-reply"


def _http_json(port: int, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data.decode("utf-8")) if data else {}
    finally:
        conn.close()


def test_serve_offloads_helpers_and_embeddings_while_gpu_busy() -> None:
    worker_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockWorkerHTTP)
    w_port = worker_srv.server_port
    w_thread = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    w_thread.start()

    gpu_started = threading.Event()
    gpu_release = threading.Event()
    backend = _BlockingGpuBackend(gpu_started, gpu_release)
    helper_ep = HttpWorkerEndpoint(name="pixel-fast", base_url=f"http://127.0.0.1:{w_port}", role="helper")
    embed_ep = HttpWorkerEndpoint(name="embed-0", base_url=f"http://127.0.0.1:{w_port}", role="embed")
    pool = WorkerPool(helpers=[helper_ep], embedders=[embed_ep])

    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        model_id="spark-main",
        quiet=True,
        worker_pool=pool,
    )
    server = create_server(backend, cfg)
    s_port = server.server_port
    s_thread = threading.Thread(target=server.serve_forever, daemon=True)
    s_thread.start()

    try:
        # 1. Verify /v1/models advertises both spark-main and pixel-fast
        st, models = _http_json(s_port, "GET", "/v1/models")
        assert st == 200
        ids = [m["id"] for m in models["data"]]
        assert "spark-main" in ids and "pixel-fast" in ids

        # 2. Occupy the primary Spark GPU scheduler in a background request
        gpu_result: list[tuple[int, dict[str, Any]]] = []

        def _call_gpu() -> None:
            gpu_result.append(
                _http_json(
                    s_port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "spark-main", "messages": [{"role": "user", "content": "hi"}]},
                )
            )

        gpu_t = threading.Thread(target=_call_gpu, daemon=True)
        gpu_t.start()
        assert gpu_started.wait(timeout=3.0)

        # 3. While Spark GPU is 100% blocked, BOTH /v1/embeddings and pixel-fast complete immediately!
        t0 = time.perf_counter()
        st_emb, emb = _http_json(s_port, "POST", "/v1/embeddings", {"input": ["alpha", "beta"]})
        assert st_emb == 200
        assert len(emb["data"]) == 2

        st_hlp, hlp = _http_json(
            s_port,
            "POST",
            "/v1/chat/completions",
            {"model": "pixel-fast", "messages": [{"role": "user", "content": "quick"}]},
        )
        assert st_hlp == 200
        assert hlp["choices"][0]["message"]["content"] == "offloaded-to-pixel"

        # Also verify Anthropic /v1/messages routes helper model cleanly off-GPU
        st_anth, anth = _http_json(
            s_port,
            "POST",
            "/v1/messages",
            {
                "model": "pixel-fast",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "quick"}],
            },
        )
        assert st_anth == 200
        assert anth["content"][0]["text"] == "offloaded-to-pixel"
        assert (time.perf_counter() - t0) < 2.0

        # 4. Thermal pause returns 503 cleanly without touching Spark GPU
        embed_ep.thermal.update(46.0)
        st_hot, hot_err = _http_json(s_port, "POST", "/v1/embeddings", {"input": "too hot"})
        assert st_hot == 503
        assert hot_err["error"]["code"] == "worker_thermal_paused"

        # 5. /health reports worker telemetry
        st_h, health = _http_json(s_port, "GET", "/health")
        assert st_h == 200
        assert health["workers"]["embedders"][0]["thermal"]["paused"] is True
        assert health["workers"]["helpers"]["pixel-fast"][0]["requests_served"] == 2

        # Release primary GPU and verify it completes cleanly
        gpu_release.set()
        gpu_t.join(timeout=3.0)
        assert gpu_result[0][0] == 200
        assert gpu_result[0][1]["choices"][0]["message"]["content"] == "spark-gpu-reply"
    finally:
        gpu_release.set()
        server.shutdown()
        server.server_close()
        worker_srv.shutdown()
        worker_srv.server_close()
