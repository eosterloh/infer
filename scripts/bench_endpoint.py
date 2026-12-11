#!/usr/bin/env python3
"""HTTP benchmark for engine.serve: TTFT, decode tok/s at ~200/~2k/~8k prompts, and 2-way concurrency."""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import platform
import statistics
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any


CODE_SNIPPET = (
    "def compute_metric(values: list[float], scale: float = 1.0) -> dict[str, float]:\n"
    "    if not values:\n"
    "        return {'count': 0.0, 'mean': 0.0, 'peak': 0.0}\n"
    "    total = sum(v * scale for v in values)\n"
    "    return {'count': float(len(values)), 'mean': total / len(values), 'peak': max(values) * scale}\n\n"
)


def _gpu_temp_c() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _cool_if_hot(limit_c: int = 85) -> int | None:
    temp = _gpu_temp_c()
    while temp is not None and temp > limit_c:
        print(f"[bench] GPU temperature {temp}C > {limit_c}C; cooling down for 15s ...", flush=True)
        time.sleep(15)
        temp = _gpu_temp_c()
    return temp


def _load_api_key(api_key: str | None, api_key_file: Path | None) -> str | None:
    if api_key:
        return api_key.strip()
    env_key = os.environ.get("INFER_API_KEY")
    if env_key:
        return env_key.strip()
    if api_key_file and api_key_file.is_file():
        return api_key_file.read_text(encoding="utf-8").strip() or None
    return None


def _http_json(
    parsed_url: urllib.parse.ParseResult,
    method: str,
    path: str,
    *,
    api_key: str | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    cls = http.client.HTTPSConnection if parsed_url.scheme == "https" else http.client.HTTPConnection
    conn = cls(parsed_url.hostname, parsed_url.port, timeout=timeout)
    try:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


def _count_tokens(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    prompt_text: str,
    *,
    api_key: str | None,
) -> int:
    status, data = _http_json(
        parsed_url,
        "POST",
        "/v1/messages/count_tokens",
        api_key=api_key,
        body={"model": model, "messages": [{"role": "user", "content": prompt_text}]},
    )
    if status != 200 or "input_tokens" not in data:
        raise RuntimeError(f"count_tokens failed: HTTP {status} {data}")
    return int(data["input_tokens"])


def _build_prompt_for_target_tokens(
    parsed_url: urllib.parse.ParseResult,
    model: str,
    target_tokens: int,
    *,
    api_key: str | None,
) -> tuple[str, int]:
    """Construct a realistic Python prompt calibrated near ``target_tokens``."""
    task = (
        "\nAbove is a Python module excerpt. Write a comprehensive, numbered Python code review "
        "covering edge cases, numerical precision, typing, error handling, and 6 concrete unit tests "
        "in Python. Be thorough and write full code examples."
    )
    base_toks = _count_tokens(parsed_url, model, task, api_key=api_key)
    one_toks = max(1, _count_tokens(parsed_url, model, CODE_SNIPPET + task, api_key=api_key) - base_toks)
    reps = max(1, round((target_tokens - base_toks) / one_toks))
    prompt = (CODE_SNIPPET * reps) + task
    actual = _count_tokens(parsed_url, model, prompt, api_key=api_key)
    # Fine-tune within ~1 snippet of target
    while actual < target_tokens - one_toks // 2:
        reps += 1
        prompt = (CODE_SNIPPET * reps) + task
        actual = _count_tokens(parsed_url, model, prompt, api_key=api_key)
    while reps > 1 and actual > target_tokens + one_toks // 2:
        reps -= 1
        prompt = (CODE_SNIPPET * reps) + task
        actual = _count_tokens(parsed_url, model, prompt, api_key=api_key)
    return prompt, actual


def _stream_chat(
    parsed_url: urllib.parse.ParseResult,
    *,
    model: str,
    prompt_text: str,
    max_tokens: int,
    api_key: str | None,
    temperature: float = 0.0,
    timeout: float = 300.0,
) -> dict[str, Any]:
    cls = http.client.HTTPSConnection if parsed_url.scheme == "https" else http.client.HTTPConnection
    conn = cls(parsed_url.hostname, parsed_url.port, timeout=timeout)
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    t_first_token: float | None = None
    content_chars = 0
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = None

    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {"status": status, "error": err_body}

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                prompt_tokens = int(chunk["usage"].get("prompt_tokens", prompt_tokens))
                completion_tokens = int(chunk["usage"].get("completion_tokens", completion_tokens))
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if t_first_token is None:
                        t_first_token = time.perf_counter() - t0
                    content_chars += len(piece)
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]

        total_s = time.perf_counter() - t0
    finally:
        conn.close()

    ttft_s = t_first_token if t_first_token is not None else total_s
    decode_s = max(total_s - ttft_s, 1e-6)
    decode_tok_s = (completion_tokens - 1) / decode_s if completion_tokens > 1 else 0.0
    prefill_tok_s = prompt_tokens / max(ttft_s, 1e-6) if prompt_tokens > 0 else 0.0
    return {
        "status": 200,
        "t_start": t0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "content_chars": content_chars,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark engine.serve over HTTP")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--api-key", default=None)
    p.add_argument("--api-key-file", type=Path, default=Path.home() / ".config" / "infer" / "api_key")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--prompt-sizes", default="200,2000,8000")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "bench" / "endpoint-bench.json")
    args = p.parse_args()

    parsed_url = urllib.parse.urlsplit(args.base_url)
    api_key = _load_api_key(args.api_key, args.api_key_file)

    h_status, health = _http_json(parsed_url, "GET", "/health")
    if h_status != 200:
        raise SystemExit(f"health check failed: HTTP {h_status} {health}")

    m_status, models = _http_json(parsed_url, "GET", "/v1/models", api_key=api_key)
    if m_status != 200 or not models.get("data"):
        raise SystemExit(f"/v1/models failed: HTTP {m_status} {models}")
    model_id = models["data"][0]["id"]

    print(f"[bench] target={args.base_url} model={model_id} max_tokens={args.max_tokens} reps={args.reps}", flush=True)

    # Warmup call so CUDA graph & allocator are warm before timed runs.
    _cool_if_hot()
    warm = _stream_chat(
        parsed_url,
        model=model_id,
        prompt_text="Write a 2-line Python function add(a, b).",
        max_tokens=32,
        api_key=api_key,
    )
    print(f"[bench] warmup: status={warm['status']} ttft={warm.get('ttft_s')}s tok={warm.get('completion_tokens')}", flush=True)

    tiers: list[dict[str, Any]] = []
    sizes = [int(x.strip()) for x in args.prompt_sizes.split(",") if x.strip()]
    for target in sizes:
        _cool_if_hot()
        prompt_text, measured_toks = _build_prompt_for_target_tokens(
            parsed_url, model_id, target, api_key=api_key
        )
        runs: list[dict[str, Any]] = []
        for rep in range(args.reps):
            _cool_if_hot()
            res = _stream_chat(
                parsed_url,
                model=model_id,
                prompt_text=prompt_text,
                max_tokens=args.max_tokens,
                api_key=api_key,
            )
            if res["status"] != 200:
                raise SystemExit(f"benchmark request failed at ~{target} tokens: {res}")
            res.pop("t_start", None)
            runs.append(res)
            print(
                f"[bench] prompt~{target} (actual={res['prompt_tokens']}) rep {rep + 1}/{args.reps}: "
                f"TTFT={res['ttft_s']}s decode={res['decode_tok_s']} tok/s "
                f"out={res['completion_tokens']} total={res['total_s']}s",
                flush=True,
            )

        tier = {
            "target_prompt_tokens": target,
            "actual_prompt_tokens": runs[0]["prompt_tokens"],
            "max_tokens": args.max_tokens,
            "reps": args.reps,
            "median_ttft_s": round(statistics.median(r["ttft_s"] for r in runs), 4),
            "median_decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in runs), 2),
            "median_prefill_tok_s": round(statistics.median(r["prefill_tok_s"] for r in runs), 2),
            "median_total_s": round(statistics.median(r["total_s"] for r in runs), 4),
            "gpu_temp_c": _gpu_temp_c(),
            "runs": runs,
        }
        tiers.append(tier)

    # 2 concurrent requests behavior (verifies FIFO single-GPU serialization, no errors).
    _cool_if_hot()
    conc_prompt, _ = _build_prompt_for_target_tokens(parsed_url, model_id, 200, api_key=api_key)
    t_wall0 = time.perf_counter()

    def _run_one(idx: int) -> dict[str, Any]:
        t_sub = time.perf_counter()
        res = _stream_chat(
            parsed_url,
            model=model_id,
            prompt_text=conc_prompt,
            max_tokens=128,
            api_key=api_key,
        )
        t_done = time.perf_counter()
        res.pop("t_start", None)
        res["worker"] = idx
        res["submitted_at_s"] = round(t_sub - t_wall0, 4)
        res["finished_at_s"] = round(t_done - t_wall0, 4)
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run_one, i) for i in range(2)]
        conc_results = [f.result() for f in futs]
    wall_s = round(time.perf_counter() - t_wall0, 4)
    conc_sorted = sorted(conc_results, key=lambda r: r["finished_at_s"])
    total_out = sum(r.get("completion_tokens", 0) for r in conc_sorted)
    conc_summary = {
        "concurrency": 2,
        "max_tokens_each": 128,
        "all_succeeded": all(r["status"] == 200 for r in conc_sorted),
        "wall_s": wall_s,
        "aggregate_tok_s": round(total_out / max(wall_s, 1e-6), 2),
        "serialized_fifo": (
            len(conc_sorted) == 2
            and conc_sorted[1]["ttft_s"] >= conc_sorted[0]["total_s"] * 0.8
        ),
        "requests": conc_sorted,
    }
    print(
        f"[bench] 2-way concurrent: ok={conc_summary['all_succeeded']} "
        f"wall={wall_s}s req0_total={conc_sorted[0]['total_s']}s "
        f"req1_ttft={conc_sorted[1]['ttft_s']}s req1_total={conc_sorted[1]['total_s']}s "
        f"agg={conc_summary['aggregate_tok_s']} tok/s",
        flush=True,
    )

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "base_url": args.base_url,
        "model": model_id,
        "health": health,
        "gpu_temp_c_end": _gpu_temp_c(),
        "tiers": tiers,
        "concurrent_2": conc_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[bench] saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
