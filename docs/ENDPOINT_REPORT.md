STATE: DONE

# infer OpenAI/Anthropic Coding Endpoint Report (`spark-6b20`)

## Live Service Summary

- **Status:** Running (`infer-serve.service` active via `systemd --user`, verified `GET /health` HTTP 200)
- **Model:** `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` (native ModelOpt calibrated NVFP4 checkpoint at `~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`)
- **Listen Address / Port:** `0.0.0.0:8000`
- **Tailscale Base URLs:**
  - OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, `/v1/responses`): `http://spark-6b20:8000/v1`
  - Anthropic-compatible (`/v1/messages`, `/v1/messages/count_tokens`): `http://spark-6b20:8000`
- **Context / Token Limits:** `--max-context 32768`, `--max-tokens 8192`, `--default-max-tokens 2048`, `--cuda-graph` enabled
- **Memory Footprint:** ~20.3 GB unified GPU memory (19.4 GB weights + KV/Mamba2 state + CUDA graph buffers), leaving ~100 GB free on the 121 GB DGX Spark
- **Startup Time:** ~102–107s cold load (5 safetensors shards, stays natively packed without dense BF16 materialization)

## Persistence & Operations

- **Systemd user unit:** `~/.config/systemd/user/infer-serve.service` (tracked in repo at `deploy/infer-serve.service`, launcher at `deploy/launch-infer-serve.sh`)
- **Restart policy:** `Restart=on-failure`, `RestartSec=5`, logs appended to `~/infer-endpoint/serve.log`
- **Linger status:** `Linger=yes` is already enabled for user `eosterloh` (`loginctl show-user eosterloh -p Linger`), so the user unit survives logout and starts on boot without `sudo`
- **Non-systemd fallback:** `scripts/infer-serve-nohup.sh {start|stop|status|restart}`
- **Other host services:** Untouched (`ollama` on 11434, Docker containers, ports 3000/3847/8787/18789, existing Tailscale Funnel on 8443)

## Authentication

- **API key file:** `~/.config/infer/api_key` (`chmod 600` inside `chmod 700` `~/.config/infer/`)
- **Server loading:** Passed via `--api-key-file ~/.config/infer/api_key` so the secret never appears in `ps`, unit files, or logs
- **Accepted headers:** `Authorization: Bearer <key>` (OpenAI clients) and `x-api-key: <key>` (Anthropic clients); unauthenticated `/v1/*` requests return HTTP `401`

## Model Selection & Comparison

Evaluated candidate checkpoints on `spark-6b20` (NVIDIA GB10, 121 GB unified memory, PyTorch 2.13+cu130) against the target of reliable minor coding quality, clean tool calling, and >= 15 tok/s decode:

| Model / Quantization | VRAM | Cold Load | Decode (short) | Decode (~4.8k) | TTFT (~4.8k) | Tool Calls | Notes |
|---|---:|---:|---:|---:|---:|---|---|
| **`NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`** (native ModelOpt, `--cuda-graph`) | **19.4 GB** | **107s** | **61.7–63.5 tok/s** | **52.1 tok/s** | **1.39s** | Clean XML (`tool_calls`) | **Selected.** Calibrated NVFP4 (attention/norms BF16, Mamba-2/MoE NVFP4, 0.996+ weight cosine similarity to BF16, 0.0 CUDA-vs-Python dequant diff). |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`--quant fp8`, `--cuda-graph`) | 32.1 GB | 322s | 57.1 tok/s | 47.3 tok/s | 1.43s | Clean XML | Identical pass/fail profile on coding benchmarks, but 3x slower restart load, +12.6 GB VRAM, and ~9% slower decode. |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`--quant nvfp4` on-load RTN) | 18.4 GB | 269s | 73.0 tok/s | — | 1.38s | Clean XML | Uncalibrated RTN degrades coding accuracy (`bench/REPORT.md` 2/16 greedy token parity vs BF16). |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (unquantized BF16) | 63.2 GB | ~374s | 32.2 tok/s | — | — | Clean XML | Consumes >50% of system RAM, 6-minute startup, half the decode throughput. |
| `Qwen3.8-27B` (BF16 / NVFP4, prior `bench/REPORT.md`) | 55.6 / ~15 GB | — | 4.5 / 9.1 tok/s | — | — | — | Below 15 tok/s usability floor (dense 27B bandwidth-bound on GB10). |
| `Mistral-7B-Instruct-v0.3` (BF16 / NVFP4) | 15.6 / 5.4 GB | ~35s | 16.0 / 33.6 tok/s | 11.3 / 24.3 tok/s | ~1.5s | Broken (loops `$$[...]`) | Tool calling unreliable; weaker coding than Nemotron-30B. |
| `Llama-3.2-3B-Instruct` (BF16) | 7.5 GB | ~15s | 34.8 tok/s | 23.7 tok/s | ~0.7s | Weak | Too small for reliable coding tasks (failed ISO-8601 parser). |

## HTTP Benchmark Results (`bench/endpoint-bench.json`)

Measured over HTTP against `http://spark-6b20:8000` (`scripts/bench_endpoint.py`, SSE streaming, `max_tokens=256`, `temperature=0`, 2 reps per tier):

| Prompt Tier | Actual Prompt Tokens | Median TTFT | Median Prefill | Median Decode | Median Total (256 out) | GPU Temp |
|---|---:|---:|---:|---:|---:|---:|
| ~200 | 154 | **0.398 s** | 387 tok/s | **63.46 tok/s** | 4.42 s | 53 C |
| ~2,000 | 2,034 | **0.906 s** | 2,244 tok/s | **58.94 tok/s** | 5.23 s | 54 C |
| ~8,000 | 7,956 | **2.106 s** | 3,778 tok/s | **48.33 tok/s** | 7.38 s | 56 C |

- **2 concurrent requests (`max_tokens=128` each, ~154 prompt tokens):** Both returned HTTP `200` with clean FIFO single-GPU serialization (`req0_total=2.45s`, `req1_ttft=2.83s`, `req1_total=4.90s`, wall `4.90s`, aggregate `52.26 tok/s`, `serialized_fifo=true`).
- **Sampled decode spot-check (`temperature=0.2`, 256 out):** TTFT `0.119s`, decode `57.6 tok/s` (eager path).
- **Thermal headroom:** Peak GPU temperature observed during all evaluation and benchmarking was `56 C` (well below the `85 C` stop limit).

## Verification & Test Results

### End-to-End Smoke Suite (`scripts/smoke_endpoint.sh` against `http://spark-6b20:8000`)

All **9/9** checks passed:
1. `GET /health` — HTTP 200 (`status=ok`, `model=NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, `max_context=32768`)
2. Auth enforcement — unauthenticated `GET /v1/models` rejected with HTTP `401`
3. `GET /v1/models` — HTTP 200, returned `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`
4. `POST /v1/chat/completions` (non-streaming) — HTTP 200, `reply='PONG'`
5. `POST /v1/chat/completions` (SSE streaming + `include_usage`) — HTTP 200, 16 chunks, `[DONE]` terminator, usage reported
6. OpenAI tool call (`read_file`) — HTTP 200, `finish_reason=tool_calls`, `tool=read_file`, `args={'path': 'README.md'}` (clean empty content, no spurious leading newline)
7. `POST /v1/responses` — HTTP 200, `status=completed`
8. `POST /v1/messages` — HTTP 200, Anthropic message envelope
9. Real coding task (`parse_iso_duration` + tests in temp dir) — HTTP 200 (558 tokens), both model-generated self-tests (`SELF_TESTS_OK`) and independent spec verifier (`PT1H30M5S`, `P2DT3H4M5.5S`, `PT45S`, `PT2.5M`, `P1D`, plus invalid cases) passed with exit code `0`
- **Additional live check:** Abrupt mid-stream client socket close during a 512-token CUDA-graph SSE stream cancelled cleanly and the follow-up request succeeded in `0.41s`.

### Unit Tests (`pytest`)

Ran across `tests/test_serve.py`, `tests/test_tool_parse.py`, `tests/test_sample.py`, `tests/test_mamba.py`, `tests/test_native_nvfp4.py`, `tests/test_load_engine.py`, `tests/test_structured.py`, `tests/test_tokenizer_format.py`, and `tests/test_agent_api.py`:

- **Result:** **107 passed, 1 skipped, 0 failed** (the 1 skip is `test_load_engine_tiny_or_skip` which requires an optional synthetic tiny model fixture).

## Bugs Found & Fixed in `infer`

1. **`engine/model.py` (`DecoderModel.dtype` detection):** Previously took `next(iter(self.weights.values())).dtype`, which picked FP32 `layers.0.mamba.A_log` on Nemotron-H checkpoints instead of BF16 `embed.weight`. That allocated `RuntimeState` KV/conv caches in FP32 (2x cache memory) and silently bypassed the fused `causal_conv1d_step` and `attn_decode` CUDA kernels. Fixed to prefer `embed.weight` (+ regression test in `tests/test_mamba.py`), improving Nemotron decode throughput by ~18% (e.g. BF16+FP8 rose from 48.4 to 57.1 tok/s) and keeping NVFP4 at 63.5 tok/s.
2. **`engine/sample.py` (CUDA seeded sampling crash):** `make_generator(seed, device)` ignored `device` and created a CPU `torch.Generator`, causing `RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'` on any CUDA request with `temperature > 0` and `seed != None`. Fixed `make_generator` to bind the target device and added a device guard in `select_next_id` (+ CUDA unit test in `tests/test_sample.py`).
3. **`engine/tool_parse.py` & `engine/serve.py` (Nemotron empty-think leading newline):** When `enable_thinking=False`, Nemotron-3-Nano's chat template ends with `<think></think>` so tool-call completions start with `\n<tool_call>...`, which leaked a stray `"\n"` text chunk before `tool_calls`. Added `starts_after_block` to `StreamParser` / `parse_model_output` and wired `after_think_close` in `engine/serve.py` (+ unit tests in `tests/test_tool_parse.py` and `tests/test_serve.py`).
4. **`engine/serve.py` (CLI ergonomics & secret hygiene):** Added `--api-key-file` / `INFER_API_KEY_FILE` (via `resolve_api_key` with clean precedence) and `--cuda-graph` (+ unit tests in `tests/test_serve.py`).
5. **`tests/test_serve.py` (import shadowing):** Changed `from tests.test_tool_parse import ...` to `from test_tool_parse import ...` so editable `gguf-py`'s top-level `tests` package in the shared venv no longer shadows `infer/tests`.

## Documentation & Harness Config

Updated `docs/PROVIDERS.md` with exact copy-paste configs for `http://spark-6b20:8000/v1` and model ID `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` covering:
- Codex CLI (`~/.codex/config.toml`, `wire_api = "responses"`)
- Claude Code (`ANTHROPIC_BASE_URL=http://spark-6b20:8000`)
- Cursor / Grok Build (including honest networking note that Cursor routes requests through Cursor's cloud backend so Tailscale-private URLs cannot be reached directly, plus `tailscale serve` vs `tailscale funnel` setup and security risks)
- Generic OpenAI clients (`openai` Python SDK, `curl`) and headless `agy` CLI

## Known Issues & Caveats

- **Cursor cloud routing:** Cursor sends model calls from Cursor's cloud servers, not from the local workstation. Using `infer` from Cursor requires temporarily exposing port 8000 via `tailscale funnel` (e.g. `tailscale funnel --bg --https=10000 8000`, keeping `--api-key-file` enabled and turning Funnel off when unused). Codex CLI, Claude Code, and local OpenAI clients work directly over private Tailscale at `http://spark-6b20:8000/v1`.
- **Single-GPU FIFO concurrency:** `engine.serve` processes one generation at a time on the GPU (up to `--max-queue 32` waiting requests). Concurrent clients serialize cleanly without errors, but latency is additive.
- **Thinking mode tradeoff:** The server defaults to `enable_thinking=False` for fast coding/tool-call turnaround (~0.4s TTFT, ~63 tok/s). On harder multi-step logic tasks, callers can opt in per request with `chat_template_kwargs: {"enable_thinking": true}` (OpenAI) or `thinking: {"type": "enabled"}` (Anthropic) and a higher `max_tokens` budget (3072–4096+), since Nemotron-3-Nano's `<think>` traces can consume 1.5k–3k tokens before emitting final code.
- **CUDA graph scope:** `--cuda-graph` accelerates greedy decode (`temperature=0`, ~63.5 tok/s). Sampled decode (`temperature > 0`) falls back to eager fused kernels (~57.6 tok/s), still nearly 4x above the 15 tok/s target.
