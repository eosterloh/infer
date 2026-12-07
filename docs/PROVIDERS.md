# Custom Provider Setup (`engine.serve`)

`engine.serve` puts an HTTP/1.1 server in front of `infer` so coding harnesses can hit a model running on the DGX Spark over LAN or Tailscale. One process serves both wire families from the same single-GPU queue:

- OpenAI: `GET /v1/models`, `POST /v1/chat/completions` (streaming + non-streaming), `POST /v1/responses` (streaming + non-streaming)
- Anthropic: `POST /v1/messages` (streaming + non-streaming, accepts `?beta=true`), `POST /v1/messages/count_tokens`
- Health / probes: `GET /health`, `HEAD /api/hello`

All generation endpoints render prompts with the checkpoint's `chat_template` (normalizing OpenAI JSON-string tool arguments to dicts for Nemotron-3-Nano and Qwen3.8 templates) and parse native tool-call outputs back into OpenAI `tool_calls` / `function_call` or Anthropic `tool_use` blocks.

## 1. Run `infer` on the DGX Spark

Start the server on the Spark (using Nemotron-3-Nano NVFP4 as an example):

```bash
cd ~/Projects/infer
source .venv/bin/activate
export PYTHONPATH=~/Projects/infer
export INFER_API_KEY="$(openssl rand -hex 24)"   # optional on private Tailscale, mandatory before any public tunnel

python -m engine.serve \
  --model ~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-context 32768 \
  --max-tokens 4096
```

Useful flags:

- `--host`: `0.0.0.0` listens on LAN and Tailscale; pass the Spark's Tailscale IP (`100.x.y.z`) to bind only to Tailscale.
- `--api-key` (or `INFER_API_KEY`): accepts either `Authorization: Bearer <key>` or `x-api-key: <key>`. Leave unset to disable auth on a private LAN/tailnet.
- `--model-name`: model ID advertised by `GET /v1/models` (defaults to the model folder name). Use repeatable `--model-alias <id>` if a client insists on a specific model name.
- `--max-context`: caps `prompt_tokens + completion_tokens` (defaults to checkpoint `max_position_embeddings`). Oversized prompts return HTTP `400` (`context_length_exceeded`).
- `--max-tokens` / `--default-max-tokens`: hard upper limit (default `4096`) and fallback when the client omits a limit (default `2048`).
- `--max-queue`: max requests waiting for the single GPU before returning `503` (default `32`). Requests whose client disconnects while queued or streaming are cancelled before finishing.
- `--enable-thinking`: opt in to `<think>` reasoning by default (off by default to keep latency down on quick edits).
- `--mtp-draft-tokens N`: enable native MTP speculative decoding on supported checkpoints (Qwen3.5/3.8, Nemotron Super).

Quick smoke check from your workstation (replace `<spark>` with the Spark's LAN IP, Tailscale IP, or MagicDNS name):

```bash
curl -fsS "http://<spark>:8000/v1/models" \
  -H "Authorization: Bearer $INFER_API_KEY"
```

If a harness expects HTTPS over Tailscale without exposing the port publicly, run `tailscale serve --bg 8000` on the Spark and use `https://<spark>.<tailnet>.ts.net` as the host root.

---

## 2. Codex CLI (`~/.codex/config.toml`)

Current Codex CLI speaks only the OpenAI Responses API (`wire_api = "responses"`; `wire_api = "chat"` was removed in early 2026 and returns a config error). `engine.serve` implements `POST /v1/responses` with SSE streaming and `function_call` / `function_call_output` (plus `custom_tool_call` / `custom_tool_call_output`).

Provider definitions must live in user-level `~/.codex/config.toml` — Codex ignores `model_provider` and `model_providers` in project-local `.codex/config.toml`. Built-in provider IDs (`openai`, `ollama`, `lmstudio`) are reserved, so pick a custom ID such as `spark-infer`.

Add the provider to `~/.codex/config.toml`:

```toml
[model_providers.spark-infer]
name = "DGX Spark (infer)"
base_url = "http://<spark>:8000/v1"
env_key = "INFER_API_KEY"
wire_api = "responses"
```

Include `/v1` in `base_url`. If you run `engine.serve` without `--api-key` on a private tailnet, omit the `env_key` line (leaving `requires_openai_auth` at its default `false` sends no auth header).

To keep your default `codex` on OpenAI and route menial tasks to the Spark on demand, put a profile file at `~/.codex/spark.config.toml`:

```toml
model_provider = "spark-infer"
model = "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
```

Then run:

```bash
export INFER_API_KEY="<your-key>"   # only needed when env_key is set
codex --profile spark
```

Or make Spark the default directly in `~/.codex/config.toml` by setting top-level `model_provider = "spark-infer"` and `model = "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"`.

Direct wire check:

```bash
curl -fsS "http://<spark>:8000/v1/responses" \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","input":"Reply with ok.","max_output_tokens":32}'
```

---

## 3. Claude Code (`ANTHROPIC_BASE_URL`)

Claude Code sends Anthropic Messages requests (`POST /v1/messages?beta=true`, optional `POST /v1/messages/count_tokens`, startup `HEAD /api/hello`), which `engine.serve` serves directly over LAN or Tailscale without a proxy or public URL.

For a single terminal session:

```bash
export ANTHROPIC_BASE_URL="http://<spark>:8000"
export ANTHROPIC_AUTH_TOKEN="${INFER_API_KEY:-local}"
export ANTHROPIC_MODEL="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ANTHROPIC_MODEL"
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
unset ANTHROPIC_API_KEY
claude
```

Notes verified against Anthropic's Claude Code gateway docs:

- Do **not** append `/v1` to `ANTHROPIC_BASE_URL` — Claude Code appends `/v1/messages` itself.
- Keep `ANTHROPIC_AUTH_TOKEN` set to a non-empty string even when `--api-key` is disabled on the Spark; otherwise Claude Code falls back to your `claude.ai` account login. (`engine.serve` accepts both `Authorization: Bearer` via `ANTHROPIC_AUTH_TOKEN` and `x-api-key` via `ANTHROPIC_API_KEY`.)
- `ANTHROPIC_DEFAULT_HAIKU_MODEL` keeps background/auxiliary turns on the same local model ID.
- Claude Code assumes a 1M context window for unrecognized model IDs; `/v1/messages/count_tokens` reports exact tokenized prompt length for `/context`, and `engine.serve` enforces `--max-context` with a `400` error if exceeded.
- To persist across sessions or subagents instead of exporting in the shell, put the same keys under `"env"` in `~/.claude/settings.json` (do not commit credentials into a repo's `.claude/settings.json`).

Direct wire check:

```bash
curl -fsS "http://<spark>:8000/v1/messages" \
  -H "Authorization: Bearer ${INFER_API_KEY:-local}" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","max_tokens":32,"messages":[{"role":"user","content":"Reply with ok."}]}'
```

---

## 4. Cursor / Grok Build (Custom OpenAI Base URL)

Cursor sends every model request through Cursor's own servers to assemble context and agent state, so **a LAN IP, `localhost`, or private Tailscale IP will not work**. You need a publicly reachable HTTPS URL in front of the Spark AND `--api-key` enabled on `engine.serve` so nobody else can hit your GPU.

1. Expose the Spark over a public HTTPS tunnel with auth enabled on `engine.serve`:
   - Tailscale Funnel: `tailscale funnel --bg 8000` -> `https://<spark>.<tailnet>.ts.net`
   - Or Cloudflare Tunnel (`cloudflared tunnel --url http://127.0.0.1:8000`) / `ngrok http 8000`
2. Verify the public URL with `curl https://<public-host>/v1/models -H "Authorization: Bearer $INFER_API_KEY"`.
3. In Cursor: **Settings → Models → API Keys**:
   - Turn on **OpenAI API Key** and paste your `INFER_API_KEY`.
   - Turn on **Override OpenAI Base URL** and enter `https://<public-host>/v1` (include `/v1`).
   - Click **+ Add Custom Model**, enter the exact model ID from `/v1/models` (for example `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`), enable it, and click **Verify**.

Known Cursor limits:

- **Public HTTPS required**: Cursor's backend calls your base URL directly; private LAN/Tailscale addresses time out.
- **Override is global for OpenAI-family models**: While **Override OpenAI Base URL** is enabled, Cursor routes OpenAI requests (including Cursor-managed OpenAI models) through your custom base URL. Toggle the override off when switching back to Cursor-managed models.
- **Chat and Agent only**: Cursor Tab autocomplete always uses Cursor's own infrastructure, not your custom endpoint.
- **Both OpenAI wire paths**: Cursor Chat uses `/v1/chat/completions` and Cursor Agent mode uses `/v1/responses`; `engine.serve` serves both.
- **Model-name validation quirk**: If Cursor rejects a custom model name during Verify, pass `--model-alias gpt-4o` (or another OpenAI-shaped name) to `engine.serve` and select that alias in Cursor.

---

## 5. Antigravity (headless `agy` CLI and ACP only)

Only drive Antigravity through headless `agy` or `agy acp` (never the desktop app). Google's current Antigravity docs draw a sharp line between the CLI and the ACP server:

### Headless `agy` CLI (`agy -p`, v1.2.15+): works via Enterprise Gateway OpenAI mode

Antigravity's documented Enterprise Gateway environment variables support `AGY_LLM_GATEWAY_WIRE_PROTOCOL=openai`, which sends OpenAI Chat Completions requests to `<AGY_LLM_GATEWAY_URL>/v1/chat/completions` and discovers models from `<AGY_LLM_GATEWAY_URL>/v1/models`:

```bash
export AGY_LLM_GATEWAY_URL="http://<spark>:8000"   # NO /v1 suffix — agy appends /v1/chat/completions
export AGY_LLM_GATEWAY_API_KEY="${INFER_API_KEY:-local}"
export AGY_LLM_GATEWAY_WIRE_PROTOCOL="openai"
export AGY_LLM_GATEWAY_MODELS="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"

agy --model NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 -p "Summarize README.md in three bullets."
```

Important caveats from Google's Antigravity docs and CLI behavior:

- **Leave `/v1` off `AGY_LLM_GATEWAY_URL`**: `agy` string-concatenates `/v1/chat/completions` (and `/v1/models` when `AGY_LLM_GATEWAY_MODELS` is unset) onto the URL. Adding `/v1` produces `/v1/v1/chat/completions` and 404s.
- **Do not set `modelProvider: "gemini"` + `GOOGLE_GEMINI_BASE_URL`**: That API-key mode only speaks Google's native Gemini `POST /v1beta/models/<id>:streamGenerateContent?alt=sse` protocol and will fail against an OpenAI/Anthropic server.
- **TLS / custom CA**: Google's enterprise gateway docs assume HTTPS (`AGY_LLM_GATEWAY_CA_CERT` for custom roots). Recent `agy` 1.5.x builds accept plain `http://` on loopback/LAN, and if your build requires HTTPS, put `tailscale serve --bg 8000` in front of `engine.serve` and use `https://<spark>.<tailnet>.ts.net`.
- **Gateway mode replaces Google account sign-in**: Consumer-plan BYOK for extra quota is not supported; unset the `AGY_LLM_GATEWAY_*` variables to return to normal Google account auth.

### Antigravity ACP (`agy acp` / `agy_acp_server`): cannot connect directly to `infer`

Google's official Antigravity Enterprise Gateway documentation explicitly states that the ACP server **only supports the `genai` (Gemini `generateContent`) wire protocol** — configuring `"wireProtocol": "openai"` / `AGY_LLM_GATEWAY_WIRE_PROTOCOL="openai"` fails with `gateway.wireProtocol 'openai' is not supported by the ACP server`. Likewise, ACP's `gemini-api-key` auth method with `GOOGLE_GEMINI_BASE_URL` speaks only Gemini `/v1beta/models/...:streamGenerateContent?alt=sse`.

Because `infer` serves OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) and does not implement Gemini `generateContent`, **`agy acp` cannot talk directly to `engine.serve`**. Use headless `agy -p` with `AGY_LLM_GATEWAY_WIRE_PROTOCOL=openai` instead, or place a Gemini-to-OpenAI protocol adapter in front of `infer` if you need ACP.

---

## 6. What Must Be Verified on the DGX Spark

This repo's CPU test suite validates the HTTP server, wire schemas, SSE streaming, tool-call round trips, queueing, limits, auth, and disconnect cancellation using a mocked engine and a tiny synthetic Llama checkpoint. It does **not** run on CUDA or real 30B weights. On the Spark, verify:

1. **Real checkpoint load + native tool-call format**: Start `engine.serve` against `~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` (or `Qwen3.8-27B`) on `--device cuda` and confirm a real tool-calling turn parses cleanly on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
2. **CUDA Graph capture + disconnect cancellation**: Stream a long reply on CUDA with `temperature=0` (GraphDecoder path), interrupt `curl` mid-stream (`Ctrl+C`), and confirm the server cancels decode, releases the CUDA graph cleanly, and serves the next request without hanging or leaking GPU memory.
3. **End-to-end harness smoke runs**:
   - `codex --profile spark` executing a multi-turn tool call (read file + edit/command) over `/v1/responses`.
   - `claude` with `ANTHROPIC_BASE_URL` executing a `tool_use` / `tool_result` round trip over `/v1/messages`.
   - `agy --model ... -p "..."` with `AGY_LLM_GATEWAY_WIRE_PROTOCOL=openai` over `/v1/chat/completions`.
   - Cursor **Verify** + one Agent prompt via a public HTTPS tunnel with `--api-key` enabled.
4. **Throughput & context ceiling**: Confirm acceptable tok/s and memory headroom at `--max-context 32768` (or desired window) under real harness system prompts (Codex and Claude Code ship multi-thousand-token system prompts + tool schemas).
