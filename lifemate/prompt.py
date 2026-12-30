"""Raw ChatML prompt rendering + tool-call parsing, so the exact prompt is ours.

fmt="json": hermes JSON <tool_call>.
fmt="xml" : Qwen3.5-style XML <function=..><parameter=..>, think prefix, "Reasoning effort" line.
fmt="q3think": fmt="json"'s system/tools/calls + the reasoning on assistant turns after the last user turn.
fmt="q35" / "q35think": Qwen3.5-4B template: XML calls, reasoning only on assistant turns after the last user turn; generation opens
            with "<think>" (thinking) or an empty think block (enable_thinking=False). Argument values render like Jinja: True/False, 3, tojson.
Internal message format: {"role": "user"|"assistant"|"tool", "content": str, "calls": [{"name", "arguments"}]}.
"""
from __future__ import annotations

import json
import re

JSON_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
JSON_TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
                   "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
XML_PREAMBLE = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
                "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n")
XML_TOOLS_HEAD = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
XML_TOOLS_TAIL = (
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning "
    "for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
    "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
EMPTY_THINK = "<think>\n\n</think>\n\n"

JSON_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
XML_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _spec(t: dict) -> str:
    return json.dumps({"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["parameters"]}}, ensure_ascii=False)


def _xml_value(v: object, jinja: bool = False) -> str:
    if isinstance(v, str):
        return v
    if jinja and not isinstance(v, (dict, list)):
        return str(v)  # Jinja prints Python values: True, 3, None
    return json.dumps(v, ensure_ascii=False)


def _calls_text(calls: list[dict], fmt: str) -> str:
    if fmt in ("json", "q3think"):
        return "\n".join("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c["arguments"]}, ensure_ascii=False) + "\n</tool_call>"
                         for c in calls)
    return "\n".join("<tool_call>\n<function=" + c["name"] + ">\n"
                     + "".join(f"<parameter={k}>\n{_xml_value(v, fmt.startswith('q35'))}\n</parameter>\n" for k, v in c["arguments"].items())
                     + "</function>\n</tool_call>" for c in calls)


def render(system: str, tools: list[dict], messages: list[dict], fmt: str, prefill: str = "") -> str:
    specs = "".join("\n" + _spec(t) for t in tools)
    if fmt in ("json", "q3think"):
        out = f"<|im_start|>system\n{system}\n\n{JSON_TOOLS_HEAD}{specs}{JSON_TOOLS_TAIL}<|im_end|>\n"
    else:
        pre = XML_PREAMBLE if fmt == "xml" else ""
        out = f"<|im_start|>system\n{pre}{XML_TOOLS_HEAD}{specs}{XML_TOOLS_TAIL}\n\n{system}<|im_end|>\n"
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        if m["role"] == "user":
            out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
        elif m["role"] == "assistant":
            body = m.get("content") or ""
            calls = _calls_text(m.get("calls") or [], fmt)
            if fmt == "q3think":
                think = f"<think>\n{(m.get('reasoning') or '').strip(chr(10))}\n</think>\n\n" if i > last_user and (i == len(messages) - 1 or m.get("reasoning")) else ""
                body = body.lstrip("\n") if think else body
                body = think + body + ("\n" if body and calls else "") + calls
            elif fmt == "json":
                body = body + ("\n" if body and calls else "") + calls
            else:
                # official template: steps after the last user turn keep their reasoning (empty -> EMPTY_THINK, byte-identical)
                think = f"<think>\n{(m.get('reasoning') or '').strip()}\n</think>\n\n" if fmt == "xml" or i > last_user else ""
                body = think + body + ("\n\n" if body and calls else "") + calls
            out += f"<|im_start|>assistant\n{body}<|im_end|>\n"
        else:  # tool: consecutive results share one user turn
            first = i == 0 or messages[i - 1]["role"] != "tool"
            last = i == len(messages) - 1 or messages[i + 1]["role"] != "tool"
            out += ("<|im_start|>user" if first else "") + f"\n<tool_response>\n{m['content']}\n</tool_response>" + ("<|im_end|>\n" if last else "")
    return out + "<|im_start|>assistant\n" + {"xml": "<think>\n", "q35think": "<think>\n", "q3think": "<think>\n", "q35": EMPTY_THINK}.get(fmt, "") + prefill


def _convert(raw: str, schema: dict) -> object:
    t = schema.get("type")
    if t == "string":
        return raw
    if t == "boolean" and raw.strip().lower() in ("true", "false"):
        return raw.strip().lower() == "true"  # Qwen3.5 renders/echoes Python-style True/False
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse(text: str, fmt: str, tool_specs: dict[str, dict]) -> tuple[str, list[dict | str]]:
    """-> (visible text without reasoning and calls, calls). A malformed call becomes an error string."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    calls: list[dict | str] = []
    if fmt in ("json", "q3think"):
        for block in JSON_CALL.findall(text):
            try:
                d = json.loads(block)
                calls.append({"name": str(d["name"]), "arguments": d.get("arguments") or {}})
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                calls.append(f"tool_call không hợp lệ: {e}")
        visible = JSON_CALL.sub("", text)
    else:
        for name, body in XML_CALL.findall(text):
            props = ((tool_specs.get(name) or {}).get("parameters") or {}).get("properties") or {}
            calls.append({"name": name, "arguments": {k: _convert(v, props.get(k, {})) for k, v in XML_PARAM.findall(body)}})
        visible = XML_CALL.sub("", text)
    return visible.strip(), calls


if __name__ == "__main__":
    tools = [{"name": "a.b", "description": "D", "parameters": {"type": "object", "properties": {"x": {"type": "string"}, "n": {"type": "integer"}}}}]
    msgs = [{"role": "user", "content": "U1"}, {"role": "assistant", "content": "Plan.", "calls": [{"name": "a.b", "arguments": {"x": "v", "n": 2}}]},
            {"role": "tool", "content": "R1"}, {"role": "user", "content": "U2"}]
    p = render("SYS", tools, msgs, "xml")
    assert p.endswith("<|im_start|>user\nU2<|im_end|>\n<|im_start|>assistant\n<think>\n") and "Plan.\n\n<tool_call>\n<function=a.b>" in p
    gen = "plan...</think>\n\n<tool_call>\n<function=a.b>\n<parameter=x>\nhello world\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>"
    assert parse(gen, "xml", {t["name"]: t for t in tools})[1] == [{"name": "a.b", "arguments": {"x": "hello world", "n": 3}}]
    pj = render("SYS", tools, msgs, "json")
    assert '<tool_call>\n{"name": "a.b", "arguments": {"x": "v", "n": 2}}\n</tool_call>' in pj and pj.endswith("<|im_start|>assistant\n")
    assert parse('<tool_call>\n{"name": "a.b", "arguments": {"x": "v"}}\n</tool_call>', "json", {})[1] == [{"name": "a.b", "arguments": {"x": "v"}}]
    print("ok")
