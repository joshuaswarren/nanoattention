"""CPU-only parsing of Qwen4's native thinking and XML/JSON tool-call syntax (stdlib only).

In reasoning-enabled turns (`thinking_prefilled=True`), Qwen4's chat template
ends the generation prompt with `<|im_start|>assistant\n<think>`, so the model's
generated completion begins inside `<think>` and emits:

    reasoning text...</think>optional reply<tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call><|im_end|>

When `reasoning_effort="off"` (`thinking_prefilled=False`), the template emits
`<think></think>` in the prompt and the completion begins directly in response
text (though optional `<think>...</think>` blocks are still stripped if present).

parse_completion() reuses flint_tool_protocol's strict JSON decoder and schema
validator, supports both `<function=...><parameter=...>...</parameter></function>`
and JSON-body `<tool_call>` payloads, never executes anything, returns
`finish_reason="length"` with no tool calls when truncated (`stopped=False` or
unclosed `<think>`), and demotes invalid/malformed calls to `finish_reason="stop"`
with empty `tool_calls`, visible raw text in `content`, and diagnostics in
`invalid_calls`.
"""

import json

from flint_tool_protocol import ProtocolError, _coerce, _json, _schemas, _validate

IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
FN_PREFIX = "<function="
FN_CLOSE = "</function>"
PARAM_PREFIX = "<parameter="
PARAM_CLOSE = "</parameter>"


def _strip_single_edge_newline(value):
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def _split_thinking(text, thinking_prefilled, stopped):
    cleaned = text.replace(IM_END, "").replace(ENDOFTEXT, "")
    if thinking_prefilled:
        if cleaned.startswith(THINK_OPEN):
            cleaned = cleaned[len(THINK_OPEN):]
        close_idx = cleaned.find(THINK_CLOSE)
        if close_idx < 0:
            invalid = [] if not stopped else ["unclosed <think>"]
            return cleaned, "", True, invalid
        reasoning = cleaned[:close_idx]
        rest = cleaned[close_idx + len(THINK_CLOSE):]
        invalid = []
        if THINK_OPEN in reasoning:
            invalid.append("nested <think> inside reasoning")
        return reasoning, rest, False, invalid

    # thinking_prefilled=False: extract any explicit <think>...</think> segments.
    reasoning_parts = []
    rest_parts = []
    invalid = []
    pos = 0
    while pos < len(cleaned):
        open_idx = cleaned.find(THINK_OPEN, pos)
        close_idx = cleaned.find(THINK_CLOSE, pos)
        if open_idx < 0 and close_idx < 0:
            rest_parts.append(cleaned[pos:])
            break
        if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
            rest_parts.append(cleaned[pos:close_idx])
            invalid.append("unmatched </think>")
            pos = close_idx + len(THINK_CLOSE)
            continue
        rest_parts.append(cleaned[pos:open_idx])
        end_idx = cleaned.find(THINK_CLOSE, open_idx + len(THINK_OPEN))
        if end_idx < 0:
            reasoning_parts.append(cleaned[open_idx + len(THINK_OPEN):])
            if stopped:
                invalid.append("unclosed <think>")
            return "".join(reasoning_parts), "".join(rest_parts), True, invalid
        thought = cleaned[open_idx + len(THINK_OPEN):end_idx]
        if THINK_OPEN in thought:
            invalid.append("nested <think> inside reasoning")
        reasoning_parts.append(thought)
        pos = end_idx + len(THINK_CLOSE)
    return "".join(reasoning_parts), "".join(rest_parts), False, invalid


def _parse_qwen4_xml_call(body, schemas, index):
    gt = body.find(">")
    if gt < 0:
        raise ProtocolError("Malformed <function=> delimiter")
    name = body[len(FN_PREFIX):gt].strip()
    if not name or "<" in name or name not in schemas:
        raise ProtocolError("Unknown or invalid function: " + name)
    schema = schemas[name]
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ProtocolError("Schema properties must be an object")

    arguments = {}
    pos = gt + 1
    while pos < len(body):
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if body.startswith(PARAM_PREFIX, pos):
            k_start = pos + len(PARAM_PREFIX)
            k_gt = body.find(">", k_start)
            if k_gt < 0:
                raise ProtocolError("Malformed <parameter=> delimiter")
            key = body[k_start:k_gt].strip()
            if not key or "<" in key or key in arguments:
                raise ProtocolError("Empty, malformed, or duplicate parameter key: " + key)
            p_end = body.find(PARAM_CLOSE, k_gt + 1)
            if p_end < 0:
                raise ProtocolError("Unclosed </parameter> for key: " + key)
            raw_val = _strip_single_edge_newline(body[k_gt + 1:p_end])
            arg_schema = properties.get(key, schema.get("additionalProperties", True))
            arguments[key] = _coerce(raw_val, arg_schema)
            pos = p_end + len(PARAM_CLOSE)
            continue
        if body.startswith(FN_CLOSE, pos):
            trailing = body[pos + len(FN_CLOSE):]
            if trailing.strip():
                raise ProtocolError("Unexpected trailing content after </function>")
            _validate(arguments, schema)
            return {
                "id": "call_" + str(index),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False),
                },
            }
        raise ProtocolError("Expected <parameter=...> or </function>")
    raise ProtocolError("Unclosed <function=" + name + ">")


def _parse_json_call(body, schemas, index):
    obj = _json(body)
    if not isinstance(obj, dict):
        raise ProtocolError("Tool call JSON must be an object")
    if "arguments" in obj and "args" in obj:
        raise ProtocolError("Tool call JSON cannot specify both arguments and args")
    if not set(obj).issubset({"name", "arguments", "args"}):
        raise ProtocolError("Unexpected keys in JSON tool call")
    name = obj.get("name")
    if not isinstance(name, str) or name not in schemas:
        raise ProtocolError("Unknown or invalid function: " + str(name))
    raw_args = obj.get("arguments", obj.get("args", {}))
    if isinstance(raw_args, str):
        raw_args = _json(raw_args)
    if not isinstance(raw_args, dict):
        raise ProtocolError("Tool arguments must be an object for " + name)
    _validate(raw_args, schemas[name])
    return {
        "id": "call_" + str(index),
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(raw_args, ensure_ascii=False, allow_nan=False),
        },
    }


def _parse_call_body(body, schemas, index):
    stripped = body.strip()
    if stripped.startswith(FN_PREFIX):
        return _parse_qwen4_xml_call(stripped, schemas, index)
    if stripped.startswith("{"):
        return _parse_json_call(stripped, schemas, index)
    raise ProtocolError("Unrecognized tool call payload inside <tool_call>")


def parse_completion(text, tools, stopped=True, thinking_prefilled=True):
    """Parse Qwen4 output into OpenAI chat completion fields."""
    if not isinstance(text, str):
        raise ProtocolError("Completion text must be a string")

    reasoning, rest, incomplete_thinking, invalid = _split_thinking(
        text, thinking_prefilled=thinking_prefilled, stopped=stopped
    )
    if not stopped or incomplete_thinking:
        if not stopped or not invalid:
            return {
                "content": rest,
                "reasoning_content": reasoning,
                "tool_calls": [],
                "finish_reason": "length",
                "invalid_calls": [],
            }
        return {
            "content": rest,
            "reasoning_content": reasoning,
            "tool_calls": [],
            "finish_reason": "stop",
            "invalid_calls": invalid,
        }

    schemas = _schemas(tools)
    visible = []
    calls = []
    pos = 0
    while pos < len(rest):
        open_idx = rest.find(TOOL_OPEN, pos)
        close_idx = rest.find(TOOL_CLOSE, pos)
        if open_idx < 0 and close_idx < 0:
            visible.append(rest[pos:])
            break
        if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
            visible.append(rest[pos:close_idx])
            invalid.append("unmatched </tool_call>")
            pos = close_idx + len(TOOL_CLOSE)
            continue
        visible.append(rest[pos:open_idx])
        end_idx = rest.find(TOOL_CLOSE, open_idx + len(TOOL_OPEN))
        if end_idx < 0:
            invalid.append("unclosed <tool_call>")
            visible.append(rest[open_idx:])
            break
        body = rest[open_idx + len(TOOL_OPEN):end_idx]
        if TOOL_OPEN in body:
            invalid.append("nested <tool_call>")
        else:
            try:
                calls.append(_parse_call_body(body, schemas, len(calls)))
            except (ValueError, ProtocolError) as error:
                invalid.append(str(error))
        pos = end_idx + len(TOOL_CLOSE)

    for chunk in visible:
        if THINK_OPEN in chunk or THINK_CLOSE in chunk:
            invalid.append("unexpected thinking delimiter in visible content")
            break

    if invalid:
        return {
            "content": rest,
            "reasoning_content": reasoning,
            "tool_calls": [],
            "finish_reason": "stop",
            "invalid_calls": invalid,
        }

    return {
        "content": "".join(visible),
        "reasoning_content": reasoning,
        "tool_calls": calls,
        "finish_reason": "tool_calls" if calls else "stop",
        "invalid_calls": [],
    }
