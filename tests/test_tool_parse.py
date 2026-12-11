"""Unit tests for chat template rendering and multi-format native tool-call parsing."""

from __future__ import annotations

import json
import random

from jinja2 import Template

from engine.tokenizer import Tokenizer, _ByteTokenizer
from engine.tool_parse import (
    StreamParser,
    normalize_tools,
    parse_model_output,
    render_chat_prompt,
)

# Faithful subset of NVIDIA-Nemotron-3-Nano / Qwen3.8 chat_template.jinja that iterates
# tool_call.arguments|items (which crashes if OpenAI JSON-string arguments are not dicts).
_NEMOTRON_JINJA = """\
{%- set enable_thinking = enable_thinking if enable_thinking is defined else True -%}
{%- if messages[0]["role"] == "system" -%}
{%- set sys_msg = messages[0]["content"] -%}
{%- set rest = messages[1:] -%}
{%- else -%}
{%- set sys_msg = "" -%}
{%- set rest = messages -%}
{%- endif -%}
{{- "<|im_start|>system\\n" ~ sys_msg -}}
{%- if tools is defined and tools | length > 0 -%}
{{- "\\n<tools>" -}}
{%- for tool in tools -%}
{%- set fn = tool.function if tool.function is defined else tool -%}
{{- "\\n<function><name>" ~ fn.name ~ "</name></function>" -}}
{%- endfor -%}
{{- "\\n</tools>" -}}
{%- endif -%}
{{- "<|im_end|>\\n" -}}
{%- for m in rest -%}
{%- if m.role == "assistant" and m.tool_calls is defined and m.tool_calls | length > 0 -%}
{{- "<|im_start|>assistant\\n" -}}
{%- if m.content %}{{ m.content ~ "\\n" }}{% endif -%}
{%- for tc in m.tool_calls -%}
{%- set fn = tc.function if tc.function is defined else tc -%}
{{- "<tool_call>\\n<function=" ~ fn.name ~ ">\\n" -}}
{%- for k, v in fn.arguments|items -%}
{{- "<parameter=" ~ k ~ ">\\n" ~ (v | tojson if v is mapping or (v is sequence and v is not string) else v | string) ~ "\\n</parameter>\\n" -}}
{%- endfor -%}
{{- "</function>\\n</tool_call>\\n" -}}
{%- endfor -%}
{{- "<|im_end|>\\n" -}}
{%- elif m.role == "tool" -%}
{{- "<|im_start|>user\\n<tool_response>\\n" ~ m.content ~ "\\n</tool_response><|im_end|>\\n" -}}
{%- else -%}
{{- "<|im_start|>" ~ m.role ~ "\\n" ~ m.content ~ "<|im_end|>\\n" -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- "<|im_start|>assistant\\n<think>\\n" if enable_thinking else "<|im_start|>assistant\\n<think></think>" -}}
{%- endif -%}
"""

_SIMPLE_NO_TOOLS_JINJA = """\
{%- for m in messages -%}
{{- "[" ~ m.role ~ "]" ~ m.content ~ "\\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}[assistant]{%- endif -%}
"""


class _JinjaInnerTokenizer:
    def __init__(self, template_src: str) -> None:
        self.chat_template = template_src
        self._tmpl = Template(template_src)
        self._byte = _ByteTokenizer(256)

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> str:
        assert not tokenize
        return self._tmpl.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._byte.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._byte.decode(ids, skip_special_tokens=skip_special_tokens)


SAMPLE_TOOLS = normalize_tools(
    [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace a snippet in a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_code": {"type": "string"},
                        "line": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "dry_run": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object"},
                        "numeric_id_str": {"type": "string"},
                    },
                    "required": ["path", "old_code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_cwd",
                "description": "Return current working directory",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
)


def _stream_parse(
    raw: str,
    *,
    tools=SAMPLE_TOOLS,
    chunk_size: int = 1,
    starts_in_think: bool = False,
    parse_tools: bool = True,
):
    parser = StreamParser(
        tools=tools,
        parse_tools=parse_tools,
        starts_in_think=starts_in_think,
    )
    events = []
    idx = 0
    rng = random.Random(42)
    while idx < len(raw):
        step = rng.randint(1, chunk_size) if chunk_size > 1 else 1
        events.extend(parser.feed(raw[idx : idx + step]))
        idx += step
    events.extend(parser.finish())
    text = "".join(e.text for e in events if e.kind == "text")
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    calls = [e.tool_call for e in events if e.kind == "tool_call" and e.tool_call is not None]
    return text, reasoning, calls


def test_nemotron_xml_tool_call_with_typed_coercion_and_indentation() -> None:
    raw = (
        "<think>\nNeed to patch foo.py cleanly.\n</think>\n"
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nsrc/foo.py\n</parameter>\n"
        "<parameter=old_code>\n    def bar():\n        return 1\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=ratio>\n0.75\n</parameter>\n"
        "<parameter=dry_run>\ntrue\n</parameter>\n"
        "<parameter=tags>\n[\"fix\", \"lint\"]\n</parameter>\n"
        "<parameter=meta>\n{\"author\": \"erick\"}\n</parameter>\n"
        "<parameter=numeric_id_str>\n0042\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
    )
    parsed = parse_model_output(raw, tools=SAMPLE_TOOLS)
    assert parsed.text == ""
    assert "patch foo.py" in parsed.reasoning
    assert len(parsed.tool_calls) == 1
    tc = parsed.tool_calls[0]
    assert tc.name == "edit_file"
    assert tc.arguments == {
        "path": "src/foo.py",
        "old_code": "    def bar():\n        return 1",
        "line": 42,
        "ratio": 0.75,
        "dry_run": True,
        "tags": ["fix", "lint"],
        "meta": {"author": "erick"},
        "numeric_id_str": "0042",
    }

    # Char-by-char and random-chunk streaming match batch output identically.
    for size in (1, 7):
        s_text, s_reason, s_calls = _stream_parse(raw, chunk_size=size)
        assert s_text == parsed.text
        assert s_reason == parsed.reasoning
        assert [(c.name, c.arguments) for c in s_calls] == [(tc.name, tc.arguments)]


def test_parallel_xml_and_zero_arg_calls_with_preamble() -> None:
    raw = (
        "Checking cwd and editing.\n"
        "<tool_call>\n<function=get_cwd>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n"
        "<parameter=old_code>\nx = 1\n</parameter>\n</function>\n</tool_call>\n"
    )
    text, _, calls = _stream_parse(raw, chunk_size=1)
    assert text == "Checking cwd and editing.\n"
    assert [(c.name, c.arguments) for c in calls] == [
        ("get_cwd", {}),
        ("edit_file", {"path": "a.py", "old_code": "x = 1"}),
    ]


def test_qwen_hermes_json_in_tool_call_tags() -> None:
    raw = (
        '<tool_call>\n{"name": "edit_file", "arguments": {"path": "x.py", "old_code": "pass"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_cwd", "parameters": {}}\n</tool_call>'
    )
    parsed = parse_model_output(raw, tools=SAMPLE_TOOLS)
    assert parsed.text == ""
    assert [(c.name, c.arguments) for c in parsed.tool_calls] == [
        ("edit_file", {"path": "x.py", "old_code": "pass"}),
        ("get_cwd", {}),
    ]
    s_text, _, s_calls = _stream_parse(raw, chunk_size=3)
    assert s_text == ""
    assert [(c.name, c.arguments) for c in s_calls] == [
        (c.name, c.arguments) for c in parsed.tool_calls
    ]


def test_llama_python_tag_and_function_json_and_mistral_formats() -> None:
    llama1 = '<|python_tag|>{"name": "edit_file", "parameters": {"path": "a.py", "old_code": "1"}}'
    p1 = parse_model_output(llama1, tools=SAMPLE_TOOLS)
    assert [(c.name, c.arguments) for c in p1.tool_calls] == [
        ("edit_file", {"path": "a.py", "old_code": "1"})
    ]

    llama2 = '<function=edit_file>{"path": "b.py", "old_code": "2"}</function>'
    p2 = parse_model_output(llama2, tools=SAMPLE_TOOLS)
    assert [(c.name, c.arguments) for c in p2.tool_calls] == [
        ("edit_file", {"path": "b.py", "old_code": "2"})
    ]

    mistral = '[TOOL_CALLS] [{"name": "get_cwd", "arguments": {}}]'
    p3 = parse_model_output(mistral, tools=SAMPLE_TOOLS)
    assert [(c.name, c.arguments) for c in p3.tool_calls] == [("get_cwd", {})]


def test_bare_json_fallback_only_matches_declared_tools() -> None:
    known = '{"name": "get_cwd", "arguments": {}}'
    p_known = parse_model_output(known, tools=SAMPLE_TOOLS)
    assert p_known.text == ""
    assert [(c.name, c.arguments) for c in p_known.tool_calls] == [("get_cwd", {})]

    # Char-by-char streaming also catches bare JSON tool call for known tool.
    s_text, _, s_calls = _stream_parse(known, chunk_size=1)
    assert s_text == ""
    assert [(c.name, c.arguments) for c in s_calls] == [("get_cwd", {})]

    # Plain JSON object that is NOT a declared tool stays plain text.
    unknown = '{"name": "not_a_tool", "status": "ok"}'
    p_unknown = parse_model_output(unknown, tools=SAMPLE_TOOLS)
    assert p_unknown.tool_calls == []
    assert p_unknown.text == unknown

    # Normal JSON answer streams immediately as text.
    plain_json = '{"status": "ok", "count": 3}'
    s_text2, _, s_calls2 = _stream_parse(plain_json, chunk_size=1)
    assert s_calls2 == []
    assert s_text2 == plain_json


def test_starts_in_think_and_unclosed_tool_call_recovery() -> None:
    raw = "thinking first</think>\n<tool_call>\n<function=get_cwd>\n</function>"
    parsed = parse_model_output(raw, tools=SAMPLE_TOOLS, starts_in_think=True)
    assert parsed.reasoning == "thinking first"
    assert parsed.text == ""
    assert [(c.name, c.arguments) for c in parsed.tool_calls] == [("get_cwd", {})]


def test_malformed_tool_call_falls_back_to_text() -> None:
    raw = "before <tool_call>not json or xml</tool_call> after"
    parsed = parse_model_output(raw, tools=SAMPLE_TOOLS)
    assert parsed.tool_calls == []
    assert parsed.text == raw


def test_render_nemotron_template_normalizes_json_string_arguments() -> None:
    tok = Tokenizer(_JinjaInnerTokenizer(_NEMOTRON_JINJA))
    messages = [
        {"role": "developer", "content": "Be concise."},
        {"role": "user", "content": "Check cwd."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        # OpenAI wire format sends arguments as a JSON string!
                        "arguments": json.dumps({"path": "a.py", "line": 3}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    prompt, add_special, opens_think = render_chat_prompt(
        tok, messages, tools=SAMPLE_TOOLS, enable_thinking=False
    )
    assert add_special is False
    assert opens_think is False
    assert "<|im_start|>system\nBe concise." in prompt
    assert "<name>edit_file</name>" in prompt
    assert "<function=edit_file>\n<parameter=path>\na.py\n</parameter>" in prompt
    assert "<tool_response>\nok\n</tool_response>" in prompt

    prompt_think, _, opens_think_on = render_chat_prompt(
        tok, [{"role": "user", "content": "hi"}], tools=SAMPLE_TOOLS, enable_thinking=True
    )
    assert opens_think_on is True
    assert prompt_think.endswith("<think>\n")


def test_render_injects_tools_when_template_lacks_tools_support_or_missing() -> None:
    tok_simple = Tokenizer(_JinjaInnerTokenizer(_SIMPLE_NO_TOOLS_JINJA))
    prompt, add_special, _ = render_chat_prompt(
        tok_simple,
        [{"role": "user", "content": "hi"}],
        tools=SAMPLE_TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_cwd"}},
    )
    assert add_special is False
    assert "<tools>" in prompt
    assert "get_cwd" in prompt
    assert "must call the tool 'get_cwd'" in prompt

    # tool_choice="none" suppresses tool injection.
    prompt_none, _, _ = render_chat_prompt(
        tok_simple,
        [{"role": "user", "content": "hi"}],
        tools=SAMPLE_TOOLS,
        tool_choice="none",
    )
    assert "<tools>" not in prompt_none

    # Byte fallback tokenizer (no chat template at all).
    tok_byte = Tokenizer(_ByteTokenizer(256))
    prompt_byte, add_special_byte, _ = render_chat_prompt(
        tok_byte, [{"role": "user", "content": "hello"}], tools=SAMPLE_TOOLS
    )
    assert add_special_byte is True
    assert "<|im_start|>user\nhello<|im_end|>" in prompt_byte
    assert "<tools>" in prompt_byte


def test_starts_after_block_strips_nemotron_leading_newline() -> None:
    # Nemotron with enable_thinking=False closes <think></think> in the prompt, then emits \n<tool_call>.
    raw_tool = (
        "\n<tool_call>\n<function=get_cwd>\n</function>\n</tool_call>\n"
    )
    parsed = parse_model_output(raw_tool, tools=SAMPLE_TOOLS, starts_after_block=True)
    assert parsed.text == ""
    assert [(c.name, c.arguments) for c in parsed.tool_calls] == [("get_cwd", {})]

    # Single leading newline before plain text is stripped, while indentation is preserved.
    parsed_code = parse_model_output("\n    def foo():\n        return 1", starts_after_block=True)
    assert parsed_code.text == "    def foo():\n        return 1"
