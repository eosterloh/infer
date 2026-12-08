"""CLI: load model (Llama or Nemotron-H) + optional greedy generate / inspect."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from engine.agent_api import inspect_capabilities, load_engine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="engine",
        description="DIY plug-and-play decoder — config-driven hybrid + agent API",
    )
    p.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Path to HF model directory (config.json + weights)",
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="torch device (default: cuda if available else cpu)",
    )
    p.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help="Override config torch_dtype (default: use config.json)",
    )
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Print capabilities from config.json only (no weight load)",
    )
    p.add_argument(
        "--skip-tokenizer-smoke",
        action="store_true",
        help="Skip encode/decode roundtrip check",
    )
    p.add_argument(
        "--prompt",
        default=None,
        help="If set, generate on this prompt (greedy unless --temperature > 0)",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Max new tokens when --prompt is set",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable cache (full recompute each step)",
    )
    p.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Do not wrap --prompt in the folder's chat template",
    )
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Leave the reasoning/think prefix open (Nano default template)",
    )
    p.add_argument(
        "--mtp-draft-tokens",
        type=int,
        default=0,
        help="Use native MTP with this many speculative tokens per verify step",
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
        help="Draft tokens per speculation round when --draft-worker is set (default: 4)",
    )
    p.add_argument(
        "--thermal-limit",
        type=float,
        default=45.0,
        help="Battery temperature ceiling (C) above which a phone draft worker pauses (default: 45.0)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature; <= 0 is greedy argmax",
    )
    p.add_argument("--top-k", type=int, default=None, help="Top-k filter (0 disables)")
    p.add_argument("--top-p", type=float, default=None, help="Nucleus probability mass")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for sampling")
    p.add_argument(
        "--json-schema",
        default=None,
        help="Constrain the reply to this JSON Schema (a file path or inline JSON)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Constrain the reply to any JSON object (same as --json-schema '{\"type\": \"object\"}')",
    )
    return p


def _load_schema(arg: str) -> object:
    path = Path(arg).expanduser()
    text = path.read_text(encoding="utf-8") if path.is_file() else arg
    return json.loads(text)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_dir: Path = args.model.expanduser().resolve()

    if not model_dir.is_dir():
        print(f"error: model dir not found: {model_dir}", file=sys.stderr)
        return 1

    print(f"model_dir={model_dir}")

    if args.inspect:
        caps = inspect_capabilities(model_dir)
        print(json.dumps(caps.to_dict(), indent=2))
        print("inspect_ok=true")
        return 0

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(
            "error: --device cuda but torch.cuda.is_available() is False",
            file=sys.stderr,
        )
        return 1

    print(f"loading weights → device={args.device} …")
    eng = load_engine(model_dir, device=args.device, dtype=args.dtype)
    if not args.skip_tokenizer_smoke:
        eng.tokenizer.smoke_test()

    info = eng.info()
    print(f"config: {info['config']}")
    print(f"params={eng.n_params:,} ({eng.n_params / 1e9:.3f}B unique storage)")
    print(f"dtype={info['dtype']} device={info['device']}")
    print(f"capabilities={json.dumps(info['capabilities'], sort_keys=True)}")
    print("tokenizer_smoke=ok")
    print("load_ok=true")

    if args.prompt is None:
        return 0

    print(f"prompt={args.prompt!r}")
    schema = None
    if args.json_schema is not None:
        schema = _load_schema(args.json_schema)
    elif args.json:
        schema = {"type": "object"}
    if schema is not None:
        print(f"json_schema={json.dumps(schema)}")
    use_cache = not args.no_cache
    apply_tmpl = False if args.raw_prompt else None
    spec_tokens = args.mtp_draft_tokens
    if args.draft_worker:
        from engine.pixel_worker import DraftWorkerClient, parse_endpoint_with_serial

        ep, serial = parse_endpoint_with_serial(args.draft_worker)
        eng.draft_worker = DraftWorkerClient.from_endpoint(
            ep,
            adb_serial=serial,
            max_battery_temp_c=args.thermal_limit,
        )
        spec_tokens = args.draft_tokens
        print(f"draft_worker={ep} draft_tokens={spec_tokens} thermal_limit={args.thermal_limit}C")
    print(f"use_cache={use_cache}")
    print(f"apply_chat_template={not args.raw_prompt}")
    print("generate:", end="", flush=True)
    pieces: list[str] = []
    for piece in eng.stream(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        use_cache=use_cache,
        apply_chat_template=apply_tmpl,
        enable_thinking=args.enable_thinking,
        num_speculative_tokens=spec_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        json_schema=schema,
    ):
        pieces.append(piece)
        print(piece, end="", flush=True)
    print()
    completion = "".join(pieces)
    print(f"completion={completion!r}")
    if schema is not None:
        try:
            json.loads(completion)
        except json.JSONDecodeError as e:
            print(f"json_ok=false ({e})")
        else:
            print("json_ok=true")
    if eng.last_json_stats is not None:
        print(f"json_stats={json.dumps(eng.last_json_stats, sort_keys=True)}")
    if eng.last_mtp_stats is not None:
        print(f"mtp_stats={json.dumps(eng.last_mtp_stats, sort_keys=True)}")
    if eng.last_spec_stats is not None:
        print(f"spec_stats={json.dumps(eng.last_spec_stats, sort_keys=True)}")
    print("generate_ok=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
