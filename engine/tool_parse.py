"""Chat template rendering and native tool-call / thinking parsing.

Supports the native tool-calling formats emitted by checkpoints ``infer`` runs:
  - Nemotron-3-Nano / Qwen3-Coder / Qwen3.8 XML:
      <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
  - Qwen2.5 / Qwen3 / Hermes JSON-in-XML:
      <tool_call>{"name": NAME, "arguments": {...}}</tool_call>
  - Llama 3.1 / 3.2:
      <|python_tag|>{"name": NAME, "parameters": {...}}
      <function=NAME>{"k": "v"}</function>
  - Mistral:
      [TOOL_CALLS] [{"name": NAME, "arguments": {...}}]
  - Bare JSON fallback when tools are declared and the reply is a JSON call for a known tool.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from engine.tokenizer import Tokenizer

_TOOL_OPEN_TAGS = (
    "<tool_call>",
    "<function=",
    "<|python_tag|>",
    "[TOOL_CALLS]",
)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

_FUNC_BLOCK_RE = re.compile(
    r"<function=([^>\s]+)\s*>([\s\S]*?)(?:</function>|$)",
    re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter=([^>\n]+)\s*>([\s\S]*?)</parameter>",
    re.DOTALL,
)
_FENCED_JSON_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)


def new_call_id(prefix: str = "call_") -> str:
    return f"{prefix}{uuid.uuid4().hex[:24]}"


@dataclass(frozen=True)
class ParsedToolCall:
    """One model-emitted tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]

    def arguments_json(self) -> str:
        return json.dumps(self.arguments, ensure_ascii=False)


@dataclass
class ParsedOutput:
    """Complete parsed assistant turn."""

    text: str = ""
    reasoning: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class StreamEvent:
    """Incremental event emitted by ``StreamParser``."""

    kind: str  # "text" | "reasoning" | "tool_call"
    text: str = ""
    tool_call: ParsedToolCall | None = None


def normalize_tools(raw_tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize OpenAI Chat, OpenAI Responses, and Anthropic tool specs to HF format."""
    if not raw_tools:
        return []
    out: list[dict[str, Any]] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            continue
        t_type = raw.get("type")
        if t_type == "function" and isinstance(raw.get("function"), dict):
            fn = raw["function"]
            name = fn.get("name")
            if not name:
                continue
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(name),
                        "description": str(fn.get("description") or ""),
                        "parameters": _normalize_parameters(fn.get("parameters")),
                    },
                }
            )
            continue
        if t_type == "function" and raw.get("name"):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(raw["name"]),
                        "description": str(raw.get("description") or ""),
                        "parameters": _normalize_parameters(raw.get("parameters")),
                    },
                }
            )
            continue
        if t_type == "custom" and raw.get("name"):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(raw["name"]),
                        "description": str(raw.get("description") or ""),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input": {
                                    "type": "string",
                                    "description": "Raw input payload for this tool.",
                                }
                            },
                            "required": ["input"],
                        },
                    },
                }
            )
            continue
        if "name" in raw and ("input_schema" in raw or "parameters" in raw):
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(raw["name"]),
                        "description": str(raw.get("description") or ""),
                        "parameters": _normalize_parameters(
                            raw.get("input_schema", raw.get("parameters"))
                        ),
                    },
                }
            )
    return out


def _normalize_parameters(schema: Any) -> dict[str, Any]:
    if isinstance(schema, dict):
        res = dict(schema)
        res.setdefault("type", "object")
        if res.get("type") == "object" and "properties" not in res:
            res["properties"] = {}
        return res
    return {"type": "object", "properties": {}}


def tool_param_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map tool name -> ``parameters.properties`` schema for typed XML parameter coercion."""
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if not name:
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        schemas[str(name)] = props if isinstance(props, dict) else {}
    return schemas


def _coerce_arguments_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw}
    if raw is None:
        return {}
    return {"value": raw}


def prepare_messages_for_template(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize canonical messages so Jinja chat templates (including Nemotron/Qwen3.8) render cleanly."""
    prepared: list[dict[str, Any]] = []
    leading_system: list[str] = []
    seen_non_system = False

    for msg in messages:
        role = str(msg.get("role", "user"))
        if role == "developer":
            role = "system"
        content = _content_to_text(msg.get("content"))

        if role == "system" and not seen_non_system:
            if content:
                leading_system.append(content)
            continue

        if not seen_non_system and leading_system:
            prepared.append({"role": "system", "content": "\n\n".join(leading_system)})
        seen_non_system = True

        entry: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            if msg.get("reasoning_content"):
                entry["reasoning_content"] = str(msg["reasoning_content"])
            raw_calls = msg.get("tool_calls")
            if raw_calls:
                norm_calls: list[dict[str, Any]] = []
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    name = str(fn.get("name", ""))
                    # Nemotron-3-Nano and Qwen3.8 Jinja templates iterate tool_call.arguments|items.
                    args = _coerce_arguments_dict(fn.get("arguments"))
                    call_obj: dict[str, Any] = {
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                    if tc.get("id"):
                        call_obj["id"] = str(tc["id"])
                    norm_calls.append(call_obj)
                if norm_calls:
                    entry["tool_calls"] = norm_calls
        elif role == "tool":
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                entry["name"] = str(msg["name"])
        elif msg.get("name"):
            entry["name"] = str(msg["name"])

        prepared.append(entry)

    if not seen_non_system and leading_system:
        prepared.append({"role": "system", "content": "\n\n".join(leading_system)})

    return prepared


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
        return "".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _template_mentions_tools(template: Any) -> bool:
    if isinstance(template, str):
        return "tools" in template
    if isinstance(template, dict):
        return any(isinstance(v, str) and "tools" in v for v in template.values())
    return False


def _fallback_tools_block(tools: list[dict[str, Any]]) -> str:
    specs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{specs}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


def _tool_choice_instruction(tool_choice: Any) -> tuple[str | None, bool]:
    """Return ``(instruction_or_none, disable_tools)`` for a tool_choice spec."""
    if tool_choice is None or tool_choice == "auto":
        return None, False
    if tool_choice == "none":
        return None, True
    if tool_choice in ("required", "any"):
        return "You must call at least one of the available tools in your response.", False
    if isinstance(tool_choice, dict):
        ctype = tool_choice.get("type")
        if ctype == "none":
            return None, True
        if ctype == "auto":
            return None, False
        if ctype in ("any", "required"):
            return "You must call at least one of the available tools in your response.", False
        if ctype == "function":
            fn = tool_choice.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tool_choice.get("name")
            if name:
                return f"You must call the tool '{name}' in your response.", False
        if ctype == "tool" and tool_choice.get("name"):
            return f"You must call the tool '{tool_choice['name']}' in your response.", False
    return None, False


def _append_system_note(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    if not note:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        existing = out[0].get("content") or ""
        out[0]["content"] = f"{existing}\n\n{note}" if existing else note
    else:
        out.insert(0, {"role": "system", "content": note})
    return out


def _render_chatml_fallback(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
) -> str:
    msgs = list(messages)
    if tools:
        msgs = _append_system_note(msgs, _fallback_tools_block(tools))
    chunks: list[str] = []
    for m in msgs:
        role = m["role"]
        content = m.get("content") or ""
        if role == "assistant" and m.get("tool_calls"):
            calls_txt = "\n".join(
                "<tool_call>\n"
                + json.dumps(
                    {
                        "name": tc["function"]["name"],
                        "arguments": tc["function"]["arguments"],
                    },
                    ensure_ascii=False,
                )
                + "\n</tool_call>"
                for tc in m["tool_calls"]
            )
            body = f"{content}\n{calls_txt}" if content else calls_txt
            chunks.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        elif role == "tool":
            chunks.append(
                f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
            )
        else:
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
    return "".join(chunks)


def render_chat_prompt(
    tokenizer: Tokenizer,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    enable_thinking: bool = False,
) -> tuple[str, bool, bool]:
    """Render messages + tools with the model's chat template (or ChatML fallback).

    Returns ``(prompt_text, add_special_tokens, prompt_opens_think)``.
    """
    norm_tools = normalize_tools(tools)
    choice_note, disable_tools = _tool_choice_instruction(tool_choice)
    active_tools = [] if disable_tools else norm_tools
    prepared = prepare_messages_for_template(messages)
    if choice_note and active_tools:
        prepared = _append_system_note(prepared, choice_note)

    if not tokenizer.has_chat_template():
        text = _render_chatml_fallback(prepared, active_tools, enable_thinking=enable_thinking)
        return text, True, _prompt_opens_think(text)

    supports_tools = _template_mentions_tools(tokenizer.chat_template)
    template_msgs = prepared
    pass_tools: list[dict[str, Any]] | None = active_tools if (active_tools and supports_tools) else None
    if active_tools and not supports_tools:
        template_msgs = _append_system_note(prepared, _fallback_tools_block(active_tools))

    rendered = _try_apply_template(
        tokenizer,
        template_msgs,
        tools=pass_tools,
        enable_thinking=enable_thinking,
    )
    if rendered is None and pass_tools:
        # Template rejected tools kwarg; fall back to system-prompt injection.
        fallback_msgs = _append_system_note(prepared, _fallback_tools_block(active_tools))
        rendered = _try_apply_template(
            tokenizer,
            fallback_msgs,
            tools=None,
            enable_thinking=enable_thinking,
        )
    if rendered is None:
        text = _render_chatml_fallback(prepared, active_tools, enable_thinking=enable_thinking)
        return text, True, _prompt_opens_think(text)
    return rendered, False, _prompt_opens_think(rendered)


def _try_apply_template(
    tokenizer: Tokenizer,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    enable_thinking: bool,
) -> str | None:
    kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
    if tools:
        kwargs["tools"] = tools
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    except Exception:
        kwargs.pop("enable_thinking", None)
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    except Exception:
        return None


def _prompt_opens_think(prompt: str) -> bool:
    last_open = prompt.rfind(_THINK_OPEN)
    if last_open == -1:
        return False
    return prompt.rfind(_THINK_CLOSE) < last_open


# ------------------------------------------------------------------ XML / JSON tool parsing


def _strip_single_edge_newline(value: str) -> str:
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def _coerce_param_value(raw: str, schema: dict[str, Any] | None) -> Any:
    value = _strip_single_edge_newline(raw)
    trimmed = value.strip()
    declared = schema.get("type") if isinstance(schema, dict) else None
    types = {declared} if isinstance(declared, str) else set(declared) if isinstance(declared, list) else set()

    if types == {"string"}:
        return value
    if "boolean" in types and trimmed.lower() in ("true", "false"):
        return trimmed.lower() == "true"
    if "integer" in types:
        try:
            parsed = json.loads(trimmed)
            if isinstance(parsed, int) and not isinstance(parsed, bool):
                return parsed
        except json.JSONDecodeError:
            pass
    if "number" in types:
        try:
            parsed = json.loads(trimmed)
            if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                return parsed
        except json.JSONDecodeError:
            pass
    if types & {"object", "array", "null"} or (types and "string" not in types):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            return value
    if not types and trimmed:
        if trimmed[0] in "{[" or trimmed in ("true", "false", "null") or _looks_like_number(trimmed):
            try:
                return json.loads(trimmed)
            except json.JSONDecodeError:
                return value
    return value


def _looks_like_number(text: str) -> bool:
    if not text:
        return False
    first = text[0]
    if first not in "-0123456789":
        return False
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def _extract_json_objects(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    out: list[Any] = []
    while idx < n:
        while idx < n and text[idx] in " \t\r\n,;":
            idx += 1
        if idx >= n:
            break
        if text[idx] not in "{[":
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            break
        out.append(obj)
        idx = end
    return out


def _calls_from_json_value(
    obj: Any,
    *,
    allowed_names: set[str] | None = None,
    id_prefix: str = "call_",
) -> list[ParsedToolCall]:
    items = obj if isinstance(obj, list) else [obj]
    calls: list[ParsedToolCall] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict) and "name" not in item:
            item = item["function"]
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if allowed_names is not None and name not in allowed_names:
            continue
        if "arguments" in item:
            raw_args = item["arguments"]
        elif "parameters" in item:
            raw_args = item["parameters"]
        else:
            raw_args = {}
        calls.append(
            ParsedToolCall(
                id=new_call_id(id_prefix),
                name=name,
                arguments=_coerce_arguments_dict(raw_args),
            )
        )
    return calls


def _parse_xml_function_blocks(
    body: str,
    param_schemas: dict[str, dict[str, Any]],
    *,
    id_prefix: str = "call_",
) -> list[ParsedToolCall]:
    calls: list[ParsedToolCall] = []
    if body.count("<function=") == 1:
        start = body.find("<function=")
        gt = body.find(">", start)
        if gt != -1:
            name = body[start + len("<function=") : gt].strip()
            end = body.rfind("</function>")
            inner = body[gt + 1 : end] if end != -1 and end > gt else body[gt + 1 :]
            if name:
                calls.append(_build_xml_call(name, inner, param_schemas, id_prefix))
                return calls
    for match in _FUNC_BLOCK_RE.finditer(body):
        name = match.group(1).strip()
        if not name:
            continue
        calls.append(_build_xml_call(name, match.group(2), param_schemas, id_prefix))
    return calls


def _build_xml_call(
    name: str,
    inner: str,
    param_schemas: dict[str, dict[str, Any]],
    id_prefix: str,
) -> ParsedToolCall:
    props = param_schemas.get(name, {})
    params: dict[str, Any] = {}
    param_matches = list(_PARAM_BLOCK_RE.finditer(inner))
    if param_matches:
        for pm in param_matches:
            pname = pm.group(1).strip()
            pval = _coerce_param_value(pm.group(2), props.get(pname))
            params[pname] = pval
    else:
        stripped = inner.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    params = parsed
            except json.JSONDecodeError:
                pass
    return ParsedToolCall(id=new_call_id(id_prefix), name=name, arguments=params)


def _parse_tool_call_body(
    body: str,
    param_schemas: dict[str, dict[str, Any]],
    *,
    id_prefix: str = "call_",
) -> list[ParsedToolCall]:
    """Parse the inside of a ``<tool_call>...</tool_call>`` block (XML or JSON)."""
    if "<function=" in body:
        calls = _parse_xml_function_blocks(body, param_schemas, id_prefix=id_prefix)
        if calls:
            return calls
    objs = _extract_json_objects(body.strip())
    calls: list[ParsedToolCall] = []
    for obj in objs:
        calls.extend(_calls_from_json_value(obj, id_prefix=id_prefix))
    return calls


def _try_parse_bare_json_calls(
    text: str,
    known_names: set[str],
    *,
    id_prefix: str = "call_",
) -> list[ParsedToolCall]:
    if not known_names:
        return []
    stripped = text.strip()
    if not stripped:
        return []
    fenced = _FENCED_JSON_RE.match(stripped)
    candidate = fenced.group(1).strip() if fenced else stripped
    if not candidate or candidate[0] not in "{[":
        return []
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    if not items or not all(isinstance(i, dict) for i in items):
        return []
    calls = _calls_from_json_value(items, allowed_names=known_names, id_prefix=id_prefix)
    if len(calls) != len(items):
        return []
    return calls


def _longest_tag_prefix_suffix(buf: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of ``buf`` that is a strict prefix of any tag."""
    best = 0
    for tag in tags:
        limit = min(len(buf), len(tag) - 1)
        for k in range(limit, best, -1):
            if buf.endswith(tag[:k]):
                best = k
                break
    return best


class StreamParser:
    """Incremental parser splitting streamed tokens into text, reasoning, and tool calls."""

    _S_TEXT = "text"
    _S_THINK = "think"
    _S_TOOL_XML = "tool_xml"
    _S_TOOL_FUNC = "tool_func"
    _S_TOOL_TAIL = "tool_tail"
    _S_BARE_JSON = "bare_json"

    def __init__(
        self,
        *,
        tools: list[dict[str, Any]] | None = None,
        parse_tools: bool = True,
        starts_in_think: bool = False,
        starts_after_block: bool = False,
        id_prefix: str = "call_",
    ) -> None:
        self._param_schemas = tool_param_schemas(tools)
        self._known_names = set(self._param_schemas)
        self._parse_tools = bool(parse_tools and tools)
        self._id_prefix = id_prefix
        self._state = self._S_THINK if starts_in_think else self._S_TEXT
        self._buf = ""
        self._tail_prefix = ""
        self._emitted_text = False
        self._emitted_tool = False
        self._after_block = bool(starts_in_think or starts_after_block)
        self._pending_ws = ""

    def _watched_text_tags(self) -> tuple[str, ...]:
        if self._parse_tools:
            return (_THINK_OPEN, *_TOOL_OPEN_TAGS)
        return (_THINK_OPEN,)

    def _emit_text(self, chunk: str, out: list[StreamEvent]) -> None:
        if not chunk:
            return
        if self._after_block:
            if not chunk.strip():
                self._pending_ws += chunk
                return
            combined = self._pending_ws + chunk
            self._pending_ws = ""
            # Drop the single separator newline that templates put after </think> or </tool_call>.
            if not self._emitted_text:
                if combined.startswith("\r\n"):
                    combined = combined[2:]
                elif combined.startswith("\n"):
                    combined = combined[1:]
            self._after_block = False
            if combined:
                self._emitted_text = True
                out.append(StreamEvent(kind="text", text=combined))
            return
        self._emitted_text = True
        out.append(StreamEvent(kind="text", text=chunk))

    def feed(self, piece: str) -> list[StreamEvent]:
        if not piece:
            return []
        self._buf += piece
        out: list[StreamEvent] = []

        while self._buf:
            if self._state == self._S_THINK:
                end = self._buf.find(_THINK_CLOSE)
                if end != -1:
                    if end > 0:
                        out.append(StreamEvent(kind="reasoning", text=self._buf[:end]))
                    self._buf = self._buf[end + len(_THINK_CLOSE) :]
                    self._state = self._S_TEXT
                    self._after_block = True
                    continue
                hold = _longest_tag_prefix_suffix(self._buf, (_THINK_CLOSE,))
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    out.append(StreamEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            if self._state == self._S_TOOL_XML:
                end = self._buf.find("</tool_call>")
                if end == -1:
                    break
                body = self._buf[:end]
                self._buf = self._buf[end + len("</tool_call>") :]
                calls = _parse_tool_call_body(
                    body, self._param_schemas, id_prefix=self._id_prefix
                )
                if calls:
                    self._pending_ws = ""
                    self._after_block = True
                    self._emitted_tool = True
                    for tc in calls:
                        out.append(StreamEvent(kind="tool_call", tool_call=tc))
                else:
                    self._after_block = False
                    self._emit_text(f"<tool_call>{body}</tool_call>", out)
                self._state = self._S_TEXT
                continue

            if self._state == self._S_TOOL_FUNC:
                end = self._buf.find("</function>")
                if end == -1:
                    break
                block = self._buf[: end + len("</function>")]
                self._buf = self._buf[end + len("</function>") :]
                calls = _parse_xml_function_blocks(
                    block, self._param_schemas, id_prefix=self._id_prefix
                )
                if calls:
                    self._pending_ws = ""
                    self._after_block = True
                    self._emitted_tool = True
                    for tc in calls:
                        out.append(StreamEvent(kind="tool_call", tool_call=tc))
                else:
                    self._after_block = False
                    self._emit_text(block, out)
                self._state = self._S_TEXT
                continue

            if self._state in (self._S_TOOL_TAIL, self._S_BARE_JSON):
                break

            # _S_TEXT
            if (
                self._parse_tools
                and not self._emitted_text
                and not self._emitted_tool
                and self._known_names
            ):
                compact = re.sub(r"\s+", "", self._buf)
                if compact and compact[0] in "{[":
                    targets = ('{"name"', '[{"name"', '{"function"')
                    if len(compact) < 12 and any(t.startswith(compact) for t in targets):
                        break
                    if compact.startswith(targets):
                        self._state = self._S_BARE_JSON
                        break

            tags = self._watched_text_tags()
            best_idx = -1
            best_tag = ""
            for tag in tags:
                idx = self._buf.find(tag)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_tag = tag

            if best_idx != -1:
                if best_idx > 0:
                    self._emit_text(self._buf[:best_idx], out)
                if best_tag == _THINK_OPEN:
                    self._buf = self._buf[best_idx + len(best_tag) :]
                    self._state = self._S_THINK
                elif best_tag == "<tool_call>":
                    self._buf = self._buf[best_idx + len(best_tag) :]
                    self._state = self._S_TOOL_XML
                elif best_tag == "<function=":
                    self._buf = self._buf[best_idx:]
                    self._state = self._S_TOOL_FUNC
                else:
                    self._tail_prefix = best_tag
                    self._buf = self._buf[best_idx + len(best_tag) :]
                    self._state = self._S_TOOL_TAIL
                continue

            hold = _longest_tag_prefix_suffix(self._buf, tags)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                self._emit_text(self._buf[:emit_len], out)
                self._buf = self._buf[emit_len:]
            break

        return out

    def finish(self) -> list[StreamEvent]:
        out: list[StreamEvent] = []
        buf, self._buf = self._buf, ""

        if self._state == self._S_THINK:
            if buf:
                out.append(StreamEvent(kind="reasoning", text=buf))
            return out

        if self._state == self._S_TOOL_XML:
            calls = _parse_tool_call_body(buf, self._param_schemas, id_prefix=self._id_prefix)
            if calls:
                self._emitted_tool = True
                for tc in calls:
                    out.append(StreamEvent(kind="tool_call", tool_call=tc))
            elif buf:
                self._after_block = False
                self._emit_text(f"<tool_call>{buf}", out)
            return out

        if self._state == self._S_TOOL_FUNC:
            calls = _parse_xml_function_blocks(
                buf, self._param_schemas, id_prefix=self._id_prefix
            )
            if calls:
                self._emitted_tool = True
                for tc in calls:
                    out.append(StreamEvent(kind="tool_call", tool_call=tc))
            elif buf:
                self._after_block = False
                self._emit_text(buf, out)
            return out

        if self._state == self._S_TOOL_TAIL:
            objs = _extract_json_objects(buf.strip())
            calls: list[ParsedToolCall] = []
            for obj in objs:
                calls.extend(_calls_from_json_value(obj, id_prefix=self._id_prefix))
            if calls:
                self._emitted_tool = True
                for tc in calls:
                    out.append(StreamEvent(kind="tool_call", tool_call=tc))
            else:
                self._after_block = False
                self._emit_text(f"{self._tail_prefix}{buf}", out)
            return out

        if self._state == self._S_BARE_JSON:
            calls = _try_parse_bare_json_calls(
                buf, self._known_names, id_prefix=self._id_prefix
            )
            if calls:
                self._emitted_tool = True
                for tc in calls:
                    out.append(StreamEvent(kind="tool_call", tool_call=tc))
            elif buf:
                self._after_block = False
                self._emit_text(buf, out)
            return out

        # _S_TEXT
        if (
            self._parse_tools
            and not self._emitted_text
            and not self._emitted_tool
            and buf
        ):
            calls = _try_parse_bare_json_calls(
                buf, self._known_names, id_prefix=self._id_prefix
            )
            if calls:
                self._emitted_tool = True
                for tc in calls:
                    out.append(StreamEvent(kind="tool_call", tool_call=tc))
                return out
        if buf:
            self._emit_text(buf, out)
        # Drop whitespace-only tail after tool calls or think blocks.
        if self._pending_ws and not self._emitted_tool and self._emitted_text:
            out.append(StreamEvent(kind="text", text=self._pending_ws))
            self._pending_ws = ""
        return out


def parse_model_output(
    raw_text: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    parse_tools: bool = True,
    starts_in_think: bool = False,
    starts_after_block: bool = False,
    id_prefix: str = "call_",
) -> ParsedOutput:
    """Parse a complete model completion into text, reasoning, and tool calls."""
    parser = StreamParser(
        tools=tools,
        parse_tools=parse_tools,
        starts_in_think=starts_in_think,
        starts_after_block=starts_after_block,
        id_prefix=id_prefix,
    )
    events = parser.feed(raw_text) + parser.finish()
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls: list[ParsedToolCall] = []
    for ev in events:
        if ev.kind == "text":
            text_parts.append(ev.text)
        elif ev.kind == "reasoning":
            reasoning_parts.append(ev.text)
        elif ev.kind == "tool_call" and ev.tool_call is not None:
            calls.append(ev.tool_call)
    text = "".join(text_parts)
    if parse_tools and tools and not calls and text:
        known = set(tool_param_schemas(tools))
        bare = _try_parse_bare_json_calls(text, known, id_prefix=id_prefix)
        if bare:
            return ParsedOutput(text="", reasoning="".join(reasoning_parts), tool_calls=bare)
    return ParsedOutput(
        text=text,
        reasoning="".join(reasoning_parts),
        tool_calls=calls,
    )
