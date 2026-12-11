# Custom Provider Setup (`engine.serve`)

`engine.serve` puts an HTTP/1.1 server in front of `infer` so coding harnesses can hit a model running on the DGX Spark (`spark-6b20`) over LAN or Tailscale. One process serves both wire families from the same single-GPU FIFO queue:

- OpenAI: `GET /v1/models`, `GET /v1/models/<id>`, `POST /v1/chat/completions` (streaming + non-streaming), `POST /v1/responses` (streaming + non-streaming)
- Anthropic: `POST /v1/messages` (streaming + non-streaming, accepts `?beta=true`), `POST /v1/messages/count_tokens`
- Health / probes: `GET /health`, `HEAD /api/hello`

All generation endpoints render prompts with the checkpoint's `chat_template` (normalizing OpenAI JSON-string tool arguments to dicts for Nemotron-3-Nano and Qwen3.8 templates) and parse native tool-call outputs back into OpenAI `tool_calls` / `function_call` or Anthropic `tool_use` blocks.

## Live Spark Endpoint

- **OpenAI Base URL (Tailscale):** `http://spark-6b20:8000/v1`
- **Anthropic Base URL (Tailscale):** `http://spark-6b20:8000`
- **Model ID (`/v1/models`):** `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`
- **API Key file on the Spark:** `~/.config/infer/api_key` (`chmod 600` inside `chmod 700` `~/.config/infer/`)

On any workstation with the key exported as `INFER_API_KEY` (or read directly on the Spark with `INFER_API_KEY="$(cat ~/.config/infer/api_key)"`):

```bash
curl -fsS "http://spark-6b20:8000/v1/models" \
  -H "Authorization: Bearer $INFER_API_KEY"
```

---

## 1. Managing `engine.serve` on the DGX Spark

The server is managed as a user systemd unit (`~/.config/systemd/user/infer-serve.service`, template in `deploy/infer-serve.service`, launcher in `deploy/launch-infer-serve.sh`):

```bash
systemctl --user status infer-serve.service
systemctl --user restart infer-serve.service
tail -f ~/infer-endpoint/serve.log
```

Fallback without systemd:

```bash
scripts/infer-serve-nohup.sh start   # also supports stop | status | restart
```

Direct CLI invocation (example):

```bash
PYTHONPATH=~/infer-endpoint/infer \
~/Projects/infer/.venv/bin/python -m engine.serve \
  --model ~/models/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 \
  --model-name NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 \
  --cuda-graph \
  --host 0.0.0.0 \
  --port 8000 \
  --max-context 32768 \
  --max-tokens 8192 \
  --default-max-tokens 2048 \
  --api-key-file ~/.config/infer/api_key
```

Useful flags:

- `--host`: `0.0.0.0` listens on LAN and Tailscale; pass the Spark's Tailscale IP (`100.105.244.125`) to bind only to Tailscale.
- `--api-key-file` / `--api-key` (or `INFER_API_KEY` / `INFER_API_KEY_FILE`): accepts either `Authorization: Bearer <key>` or `x-api-key: <key>`. Prefer `--api-key-file ~/.config/infer/api_key` so the secret never appears in `ps` or unit files.
- `--model-name`: model ID advertised by `GET /v1/models` (defaults to the model folder name). Use repeatable `--model-alias <id>` if a client insists on a specific model name.
- `--quant`: on-load weight quantization (`fp8`, `nvfp4`, `int4`, `none`). Native ModelOpt NVFP4/FP8 checkpoints stay packed automatically without `--quant`.
- `--cuda-graph`: enables CUDA graph capture for greedy decode (`temperature=0`, sets `INFER_CUDA_GRAPH=1`).
- `--max-context`: caps `prompt_tokens + completion_tokens` (defaults to checkpoint `max_position_embeddings`). Oversized prompts return HTTP `400` (`context_length_exceeded`).
- `--max-tokens` / `--default-max-tokens`: hard upper limit and fallback when the client omits a limit.
- `--max-queue`: max requests waiting for the single GPU before returning `503` (default `32`). Requests whose client disconnects while queued or streaming are cancelled before finishing.
- `--enable-thinking`: opt in to `<think>` reasoning by default (off by default to keep latency low on quick coding tasks; clients can also override per request via `chat_template_kwargs: {"enable_thinking": true}` on OpenAI or `thinking: {"type": "enabled"}` on Anthropic).
- `--mtp-draft-tokens N`: enable native MTP speculative decoding on supported checkpoints (Qwen3.5/3.8, Nemotron Super).

---

## 2. Codex CLI (`~/.codex/config.toml`)

Current Codex CLI speaks the OpenAI Responses API (`wire_api = "responses"`). `engine.serve` implements `POST /v1/responses` with SSE streaming and `function_call` / `function_call_output` (plus `custom_tool_call` / `custom_tool_call_output`).

Provider definitions must live in user-level `~/.codex/config.toml` — Codex ignores `model_provider` and `model_providers` in project-local `.codex/config.toml`. Built-in provider IDs (`openai`, `ollama`, `lmstudio`) are reserved, so use a custom ID such as `spark-infer`.

Add the provider to `~/.codex/config.toml`:

```toml
[model_providers.spark-infer]
name = "DGX Spark (infer)"
base_url = "http://spark-6b20:8000/v1"
env_key = "INFER_API_KEY"
wire_api = "responses"

[profiles.spark]
model_provider = "spark-infer"
model = "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
```

Include `/v1` in `base_url`. Copy the key from `~/.config/infer/api_key` on `spark-6b20` into your workstation's `INFER_API_KEY` env var, then run:

```bash
export INFER_API_KEY="<contents of ~/.config/infer/api_key on spark-6b20>"
codex --profile spark
```

Or make Spark the default directly in `~/.codex/config.toml` by setting top-level `model_provider = "spark-infer"` and `model = "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"`.

Direct wire check:

```bash
curl -fsS "http://spark-6b20:8000/v1/responses" \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","input":"Reply with ok.","max_output_tokens":32}'
```

---

## 3. Claude Code (`ANTHROPIC_BASE_URL`)

Claude Code sends Anthropic Messages requests (`POST /v1/messages?beta=true`, optional `POST /v1/messages/count_tokens`, startup `HEAD /api/hello`), which `engine.serve` serves directly over Tailscale without a proxy or public URL.

For a single terminal session:

```bash
export ANTHROPIC_BASE_URL="http://spark-6b20:8000"
export ANTHROPIC_AUTH_TOKEN="$INFER_API_KEY"
export ANTHROPIC_MODEL="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$ANTHROPIC_MODEL"
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
unset ANTHROPIC_API_KEY
claude
```

Notes:

- Do **not** append `/v1` to `ANTHROPIC_BASE_URL` — Claude Code appends `/v1/messages` itself.
- Keep `ANTHROPIC_AUTH_TOKEN` set to the API key (or a non-empty string if auth is disabled); otherwise Claude Code falls back to `claude.ai` account login. (`engine.serve` accepts both `Authorization: Bearer` via `ANTHROPIC_AUTH_TOKEN` and `x-api-key` via `ANTHROPIC_API_KEY`.)
- `ANTHROPIC_DEFAULT_HAIKU_MODEL` keeps background/auxiliary turns on the same local model ID.
- `/v1/messages/count_tokens` reports exact tokenized prompt length, and `engine.serve` enforces `--max-context 32768` with a `400` error if exceeded.
- To persist across sessions, put the same keys under `"env"` in `~/.claude/settings.json` (do not commit credentials into a repo's `.claude/settings.json`).

Direct wire check:

```bash
curl -fsS "http://spark-6b20:8000/v1/messages" \
  -H "Authorization: Bearer $INFER_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4","max_tokens":32,"messages":[{"role":"user","content":"Reply with ok."}]}'
```

---

## 4. Cursor / Grok Build (Custom OpenAI Base URL)

### Important networking caveat

**Cursor routes model requests through Cursor's own cloud backend servers** to assemble context and agent state. That means a private Tailscale-only address like `http://spark-6b20:8000/v1` (or `tailscale serve`, which only serves HTTPS inside your tailnet) **will not be reachable from Cursor's backend** and will fail **Verify** / time out.

You have two Tailscale options — understand the difference before choosing:

1. **`tailscale serve` (tailnet-private HTTPS — NOT reachable by Cursor cloud):**
   ```bash
   tailscale serve --bg 8000
   # Exposes https://spark-6b20.<your-tailnet>.ts.net ONLY to devices logged into your tailnet.
   ```
   Use this for local clients on your Mac/workstation (Codex CLI, Claude Code, Python SDK, `agy`) that require HTTPS without exposing anything publicly. Cursor's cloud servers cannot reach it.

2. **`tailscale funnel` (public HTTPS — required for Cursor):**
   ```bash
   # Use a dedicated HTTPS port if another service already owns 443/8443 on Funnel:
   tailscale funnel --bg --https=10000 8000
   # Exposes https://spark-6b20.<your-tailnet>.ts.net:10000 to the public internet.
   ```
   **Honest risk assessment for `tailscale funnel`:**
   - **Public attack surface:** Any host on the internet can connect to that HTTPS URL and hit `/health` (unauthenticated) or attempt requests against `/v1/*`.
   - **Single-secret gatekeeper:** Authentication relies entirely on the 192-bit bearer token in `~/.config/infer/api_key`. Never disable `--api-key-file` while Funnel is active, and rotate `~/.config/infer/api_key` immediately if leaked.
   - **DoS / queue exhaustion risk:** `engine.serve` has no per-IP rate limiting or WAF; a flood of requests can saturate HTTP threads (though unauthorized requests fail fast with `401` before reaching the GPU queue).
   - **No mTLS / IP allowlist:** Tailscale Funnel does not restrict source IPs to Cursor's servers.
   - **Recommendation:** Turn Funnel on only when you need Cursor (`tailscale funnel --https=10000 off` when done), and prefer Tailscale-private `http://spark-6b20:8000/v1` for Codex CLI, Claude Code, and local OpenAI clients.

### Cursor setup steps (once reachable over public HTTPS)

1. Verify reachability from outside your LAN:
   ```bash
   curl -fsS "https://spark-6b20.<your-tailnet>.ts.net:10000/v1/models" \
     -H "Authorization: Bearer $INFER_API_KEY"
   ```
2. In Cursor: **Settings → Models → API Keys**:
   - Turn on **OpenAI API Key** and paste the contents of `~/.config/infer/api_key` from `spark-6b20`.
   - Turn on **Override OpenAI Base URL** and enter `https://spark-6b20.<your-tailnet>.ts.net:10000/v1` (include `/v1`).
   - Click **+ Add Custom Model**, enter `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, enable it, and click **Verify**.

Known Cursor limits:

- **Override is global for OpenAI-family models:** While **Override OpenAI Base URL** is enabled, Cursor routes OpenAI requests (including Cursor-managed OpenAI models) through your custom base URL. Toggle it off when switching back to Cursor-managed models.
- **Chat and Agent only:** Cursor Tab autocomplete always uses Cursor's own infrastructure.
- **Both OpenAI wire paths:** Cursor Chat uses `/v1/chat/completions` and Cursor Agent uses `/v1/responses`; `engine.serve` serves both.
- **Model-name validation quirk:** If Cursor rejects `NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` during Verify, add `INFER_EXTRA_ARGS="--model-alias gpt-4o"` in `deploy/infer-serve.service`, restart the service, and select `gpt-4o` in Cursor.

---

## 5. Generic OpenAI Clients (Python SDK / `curl`)

Any OpenAI-compatible client on your Tailscale network can point straight at `http://spark-6b20:8000/v1`:

### Environment variables (universal OpenAI convention)

```bash
export OPENAI_BASE_URL="http://spark-6b20:8000/v1"
export OPENAI_API_KEY="<contents of ~/.config/infer/api_key on spark-6b20>"
export OPENAI_MODEL="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
```

### Python `openai` SDK

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://spark-6b20:8000/v1",
    api_key=os.environ["OPENAI_API_KEY"],
)

resp = client.chat.completions.create(
    model="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
    messages=[{"role": "user", "content": "Write a Python function to check if n is prime."}],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### `curl` (streaming SSE)

```bash
curl -fsS -N "http://spark-6b20:8000/v1/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Explain Python generators in two sentences."}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

---

## 6. Antigravity (headless `agy` CLI only)

Only drive Antigravity through headless `agy -p` (v1.2.15+) via Enterprise Gateway OpenAI mode (`AGY_LLM_GATEWAY_WIRE_PROTOCOL=openai`):

```bash
export AGY_LLM_GATEWAY_URL="http://spark-6b20:8000"   # NO /v1 suffix — agy appends /v1/chat/completions
export AGY_LLM_GATEWAY_API_KEY="$INFER_API_KEY"
export AGY_LLM_GATEWAY_WIRE_PROTOCOL="openai"
export AGY_LLM_GATEWAY_MODELS="NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"

agy --model NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 -p "Summarize README.md in three bullets."
```

Note that Antigravity ACP (`agy acp`) only supports the `genai` (Gemini `generateContent`) wire protocol and cannot connect directly to `engine.serve`.

---

## 7. Verification & Benchmarking on `spark-6b20`

Run the included end-to-end smoke suite and HTTP benchmark directly against the live endpoint:

```bash
# End-to-end smoke tests (health, 401 auth, /v1/models, sync + SSE chat, tool call, /v1/responses, /v1/messages, real Python coding task)
scripts/smoke_endpoint.sh

# HTTP latency/throughput benchmark (~200, ~2k, ~8k prompts + 2-way concurrency)
~/Projects/infer/.venv/bin/python scripts/bench_endpoint.py --base-url http://127.0.0.1:8000
```

See `docs/ENDPOINT_REPORT.md` for measured numbers on `spark-6b20`.
