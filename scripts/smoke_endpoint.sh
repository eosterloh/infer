#!/usr/bin/env bash
# End-to-end HTTP smoke test suite for engine.serve.
# Never prints or echoes the API key.
set -euo pipefail

BASE_URL="${INFER_BASE_URL:-http://127.0.0.1:8000}"
KEY_FILE="${INFER_API_KEY_FILE:-$HOME/.config/infer/api_key}"
PYTHON_BIN="${INFER_PYTHON:-/home/eosterloh/Projects/infer/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ -n "${INFER_API_KEY:-}" ]]; then
  API_KEY="$INFER_API_KEY"
elif [[ -f "$KEY_FILE" ]]; then
  API_KEY="$(tr -d '\r\n' < "$KEY_FILE")"
else
  echo "FAIL: no INFER_API_KEY set and key file missing at $KEY_FILE" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Put auth header in a chmod 600 curl config so the secret never appears in ps/argv.
CURL_AUTH_CFG="$TMP_DIR/curl_auth.cfg"
umask 077
printf 'header = "Authorization: Bearer %s"\n' "$API_KEY" > "$CURL_AUTH_CFG"
chmod 600 "$CURL_AUTH_CFG"

PASS=0
FAIL=0
record() {
  local name="$1"
  local ok="$2"
  local detail="$3"
  if [[ "$ok" == "1" ]]; then
    PASS=$((PASS + 1))
    printf "[PASS] %-28s %s\n" "$name" "$detail"
  else
    FAIL=$((FAIL + 1))
    printf "[FAIL] %-28s %s\n" "$name" "$detail"
  fi
}

# 1. GET /health
health_out="$TMP_DIR/health.json"
health_code="$(curl -sS -o "$health_out" -w '%{http_code}' "$BASE_URL/health" || echo 000)"
if [[ "$health_code" == "200" ]] && "$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d.get("status")=="ok"' "$health_out" 2>/dev/null; then
  record "GET /health" 1 "HTTP 200 ($(cat "$health_out"))"
else
  record "GET /health" 0 "HTTP $health_code"
fi

# 2. Auth enforcement (unauthenticated GET /v1/models must return 401)
unauth_code="$(curl -sS -o /dev/null -w '%{http_code}' "$BASE_URL/v1/models" || echo 000)"
if [[ "$unauth_code" == "401" ]]; then
  record "Auth required (401)" 1 "unauthenticated /v1/models rejected with HTTP 401"
else
  record "Auth required (401)" 0 "expected HTTP 401, got $unauth_code"
fi

# 3. GET /v1/models
models_out="$TMP_DIR/models.json"
models_code="$(curl -sS -K "$CURL_AUTH_CFG" -o "$models_out" -w '%{http_code}' "$BASE_URL/v1/models" || echo 000)"
MODEL_ID=""
if [[ "$models_code" == "200" ]]; then
  MODEL_ID="$("$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["object"]=="list" and d["data"]; print(d["data"][0]["id"])' "$models_out" 2>/dev/null || true)"
fi
if [[ -n "$MODEL_ID" ]]; then
  record "GET /v1/models" 1 "HTTP 200, model=$MODEL_ID"
else
  record "GET /v1/models" 0 "HTTP $models_code"
  MODEL_ID="local-model"
fi

# 4. Non-streaming POST /v1/chat/completions
sync_out="$TMP_DIR/sync.json"
sync_code="$(curl -sS -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -o "$sync_out" -w '%{http_code}' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: PONG\"}],\"max_tokens\":32,\"temperature\":0}" \
  "$BASE_URL/v1/chat/completions" || echo 000)"
if [[ "$sync_code" == "200" ]] && sync_detail="$("$PYTHON_BIN" - "$sync_out" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["object"] == "chat.completion"
msg = d["choices"][0]["message"]["content"]
assert isinstance(msg, str) and len(msg.strip()) > 0
u = d["usage"]
assert u["prompt_tokens"] > 0 and u["completion_tokens"] > 0
print(f"reply={msg.strip()[:40]!r} tok={u['completion_tokens']}")
PY
)"; then
  record "Chat (non-streaming)" 1 "$sync_detail"
else
  record "Chat (non-streaming)" 0 "HTTP $sync_code ${sync_detail:-}"
fi

# 5. Streaming SSE POST /v1/chat/completions
sse_out="$TMP_DIR/stream.sse"
sse_code="$(curl -sS -N -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -o "$sse_out" -w '%{http_code}' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 5 separated by commas.\"}],\"max_tokens\":48,\"temperature\":0,\"stream\":true,\"stream_options\":{\"include_usage\":true}}" \
  "$BASE_URL/v1/chat/completions" || echo 000)"
if [[ "$sse_code" == "200" ]] && sse_detail="$("$PYTHON_BIN" - "$sse_out" <<'PY' 2>&1
import json, sys
raw = open(sys.argv[1], encoding="utf-8").read()
lines = [l[len("data:"):].strip() for l in raw.splitlines() if l.startswith("data:")]
assert lines and lines[-1] == "[DONE]", f"missing [DONE]: {lines[-2:]}"
chunks = [json.loads(x) for x in lines[:-1]]
text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
usage_chunks = [c["usage"] for c in chunks if c.get("usage")]
assert text.strip(), "empty streamed content"
assert usage_chunks and usage_chunks[-1]["completion_tokens"] > 0
print(f"chunks={len(chunks)} text={text.strip()[:40]!r} tok={usage_chunks[-1]['completion_tokens']}")
PY
)"; then
  record "Chat (SSE streaming)" 1 "$sse_detail"
else
  record "Chat (SSE streaming)" 0 "HTTP $sse_code ${sse_detail:-}"
fi

# 6. Tool-call request (OpenAI tools -> tool_calls)
tool_out="$TMP_DIR/tool.json"
tool_payload="$("$PYTHON_BIN" - "$MODEL_ID" <<'PY'
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Use the read_file tool to inspect README.md."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path"}},
                "required": ["path"],
            },
        },
    }],
    "max_tokens": 128,
    "temperature": 0,
}))
PY
)"
tool_code="$(curl -sS -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -o "$tool_out" -w '%{http_code}' \
  -d "$tool_payload" \
  "$BASE_URL/v1/chat/completions" || echo 000)"
if [[ "$tool_code" == "200" ]] && tool_detail="$("$PYTHON_BIN" - "$tool_out" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ch = d["choices"][0]
assert ch["finish_reason"] == "tool_calls", f"finish_reason={ch['finish_reason']}"
tcs = ch["message"].get("tool_calls") or []
assert len(tcs) >= 1, "no tool_calls"
tc = tcs[0]
assert tc["function"]["name"] == "read_file", f"wrong tool {tc}"
args = json.loads(tc["function"]["arguments"])
assert args.get("path") == "README.md", f"unexpected args {args}"
print(f"tool={tc['function']['name']} args={args}")
PY
)"; then
  record "Tool call (OpenAI)" 1 "$tool_detail"
else
  record "Tool call (OpenAI)" 0 "HTTP $tool_code ${tool_detail:-}"
fi

# 7. OpenAI Responses API (/v1/responses) & Anthropic Messages API (/v1/messages)
resp_out="$TMP_DIR/responses.json"
resp_code="$(curl -sS -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -o "$resp_out" -w '%{http_code}' \
  -d "{\"model\":\"$MODEL_ID\",\"input\":\"Reply with ok.\",\"max_output_tokens\":24,\"temperature\":0}" \
  "$BASE_URL/v1/responses" || echo 000)"
if [[ "$resp_code" == "200" ]] && resp_detail="$("$PYTHON_BIN" - "$resp_out" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["object"] == "response" and d["status"] == "completed"
assert d["output_text"].strip()
print(f"id={d['id']} text={d['output_text'].strip()[:30]!r}")
PY
)"; then
  record "POST /v1/responses" 1 "$resp_detail"
else
  record "POST /v1/responses" 0 "HTTP $resp_code ${resp_detail:-}"
fi

anth_out="$TMP_DIR/messages.json"
anth_code="$(curl -sS -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -o "$anth_out" -w '%{http_code}' \
  -d "{\"model\":\"$MODEL_ID\",\"max_tokens\":24,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with ok.\"}]}" \
  "$BASE_URL/v1/messages" || echo 000)"
if [[ "$anth_code" == "200" ]] && anth_detail="$("$PYTHON_BIN" - "$anth_out" <<'PY' 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["type"] == "message" and d["role"] == "assistant"
text = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text")
assert text.strip()
print(f"id={d['id']} text={text.strip()[:30]!r}")
PY
)"; then
  record "POST /v1/messages" 1 "$anth_detail"
else
  record "POST /v1/messages" 0 "HTTP $anth_code ${anth_detail:-}"
fi

# 8. Real small coding task: ISO-8601 duration parser + tests, executed in temp dir
code_out="$TMP_DIR/coding.json"
code_payload="$("$PYTHON_BIN" - "$MODEL_ID" <<'PY'
import json, sys
prompt = (
    "Write a standalone Python script inside a single ```python ... ``` code block (no prose before or after). "
    "Implement `parse_iso_duration(s: str) -> float` using a regular expression to parse ISO-8601 duration strings "
    "containing days, hours, minutes, and seconds (such as `PT1H30M5S`, `P2DT3H4M5.5S`, `PT45S`, `PT2.5M`, `P1D`) "
    "into total seconds as a float (1D=86400s, 1H=3600s, 1M=60s after T, 1S=1s). "
    "Raise `ValueError` on invalid inputs (empty string, missing leading P, bare `P` or `PT`, or unrecognized characters). "
    "In the same script under `if __name__ == \"__main__\":`, include assert-based tests covering valid cases "
    "(write multi-unit expected totals as arithmetic expressions like `2 * 86400 + 3 * 3600 + 4 * 60 + 5.5`) "
    "and invalid cases, and print `SELF_TESTS_OK`."
)
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 1024,
    "temperature": 0,
}))
PY
)"
code_http="$(curl -sS -K "$CURL_AUTH_CFG" \
  -H "Content-Type: application/json" \
  -o "$code_out" -w '%{http_code}' \
  -d "$code_payload" \
  "$BASE_URL/v1/chat/completions" || echo 000)"

if [[ "$code_http" == "200" ]] && code_detail="$("$PYTHON_BIN" - "$code_out" "$TMP_DIR" <<'PY' 2>&1
import json, re, subprocess, sys
from pathlib import Path

d = json.load(open(sys.argv[1]))
tmp = Path(sys.argv[2])
content = d["choices"][0]["message"]["content"] or ""
blocks = re.findall(r"```(?:python)?\s*\n([\s\S]*?)```", content)
src = blocks[0] if blocks else content
script = tmp / "iso_duration.py"
script.write_text(src, encoding="utf-8")

# 1) Run the model-returned tests directly
run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=15)
assert run.returncode == 0 and "SELF_TESTS_OK" in run.stdout, (
    f"model tests failed rc={run.returncode} out={run.stdout!r}: {run.stderr.strip()}"
)

# 2) Independently import and test parse_iso_duration against spec cases
verify = """
import math, sys
sys.path.insert(0, %r)
from iso_duration import parse_iso_duration

assert math.isclose(parse_iso_duration("PT1H30M5S"), 5405.0)
assert math.isclose(parse_iso_duration("P2DT3H4M5.5S"), 183845.5)
assert math.isclose(parse_iso_duration("PT45S"), 45.0)
assert math.isclose(parse_iso_duration("PT2.5M"), 150.0)
assert math.isclose(parse_iso_duration("P1D"), 86400.0)
for bad in ("", "P", "PT", "1H30M", "invalid"):
    try:
        parse_iso_duration(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for {bad!r}")
print("VERIFIED_OK")
""" % str(tmp)
vrun = subprocess.run([sys.executable, "-c", verify], capture_output=True, text=True, timeout=15)
assert vrun.returncode == 0 and "VERIFIED_OK" in vrun.stdout, f"spec verify failed: {vrun.stderr.strip()}"
print(f"model_tests=PASS spec_verify=PASS tok={d['usage']['completion_tokens']}")
PY
)"; then
  record "Coding task (ISO-8601)" 1 "$code_detail"
else
  record "Coding task (ISO-8601)" 0 "HTTP $code_http ${code_detail:-}"
fi

echo ""
echo "Summary: $PASS passed, $FAIL failed"
[[ "$FAIL" -eq 0 ]]
