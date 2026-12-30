"""Minimal OpenAI-compatible chat client (stdlib only). Reads AI_BASE_URL / API_KEY (+ optional AI_API_PREFIX, default /v1)
from env or ./.env; never prints them.

    python -m lifemate.llm          # lists /v1/models and sends one test chat
"""
from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", 60))
RETRIES = 6  # network errors: ~30 s of backoff
RATE_RETRIES = 12
MIN_INTERVAL_S = 0.0
_gate, _next_slot = threading.Lock(), [0.0]


def _throttle() -> None:
    """Space request starts across all threads."""
    with _gate:
        wait = _next_slot[0] - time.monotonic()
        _next_slot[0] = max(_next_slot[0], time.monotonic()) + MIN_INTERVAL_S
    if wait > 0:
        time.sleep(wait)


def load_env(path: str = ".env") -> None:
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _request(path: str, payload: dict | None = None, env: str = "AI") -> dict:
    """env = prefix of the variables that hold the server's URL and key (AI -> AI_BASE_URL, API_KEY)."""
    load_env()
    base = os.environ[f"{env}_BASE_URL"].rstrip("/")
    url = f"{base}{'' if base.endswith('/v1') else os.environ.get(f'{env}_API_PREFIX', '/v1')}{path}"
    key = os.environ["API_KEY" if env == "AI" else f"{env}_API_KEY"]
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    attempt, limited = 0, 0
    while True:
        _throttle()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 and limited < RATE_RETRIES:  # rate limit: wait it out
                limited += 1
                after = e.headers.get("Retry-After") or ""
                time.sleep(float(after) if after.replace(".", "", 1).isdigit() else min(60, 2 ** limited))
                continue
            if e.code < 500 or attempt >= RETRIES - 1:
                raise
            attempt += 1
            time.sleep(2 * attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):  # server hiccups (incl. dropped
            # keep-alive: RemoteDisconnected)
            if attempt >= RETRIES - 1:
                raise
            attempt += 1
            time.sleep(2 * attempt)


def models(env: str = "AI") -> list[str]:
    return [m["id"] for m in _request("/models", env=env)["data"]]


def chat(messages: list[dict], model: str, tools: list[dict] | None = None, max_tokens: int = 512, **extra: object) -> dict:
    """Greedy (temperature 0, seed 0). Returns the raw choices[0].message plus usage."""
    payload = {"model": model, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens, **extra}
    if tools:
        payload["tools"] = tools
    out = _request("/chat/completions", payload)
    return {**out["choices"][0]["message"], "usage": out.get("usage"), "finish_reason": out["choices"][0].get("finish_reason")}


def complete(prompt: str, model: str, max_tokens: int = 512, stop: list[str] | None = None, env: str = "AI",
             temperature: float = 0, seed: int = 0, ctx: tuple | None = None) -> dict:
    """Raw-prompt completion, greedy by default: {"text", "finish_reason", "usage"}."""
    assert temperature == 0 or env != "AI", "the student / inference model must decode greedily (rules)"
    out = _request("/completions", {"model": model, "prompt": prompt, "temperature": temperature, "seed": seed, "max_tokens": max_tokens,
                                     "stop": stop or ["<|im_end|>"], "skip_special_tokens": False}, env)  # keep <tool_call>/<think> markers
    return {"text": out["choices"][0]["text"], "finish_reason": out["choices"][0].get("finish_reason"), "usage": out.get("usage")}


def to_chat(system: str, tools: list[dict], msgs: list[dict], fmt: str) -> list[dict]:
    """Our context -> plain chat messages that the official Qwen3.5 template renders to exactly prompt.render's bytes, without the
    API's tools/tool_calls fields (some gateways reject dotted tool names like "smart_home.get_status"):
    system = the template's own "# Tools" block + our system text; assistant = "<think>..</think>" + XML calls in content (the
    template splits the reasoning itself); tool results = a user turn of <tool_response> blocks (the template treats it as one)."""
    from lifemate import prompt as P

    pre = P.XML_PREAMBLE if fmt == "xml" else ""
    out = [{"role": "system", "content": pre + P.XML_TOOLS_HEAD + "".join("\n" + P._spec(t) for t in tools) + P.XML_TOOLS_TAIL + "\n\n" + system}]
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            calls = P._calls_text(m.get("calls") or [], fmt)
            body = (m.get("content") or "") + ("\n\n" if m.get("content") and calls else "") + calls
            think = (m.get("reasoning") or "").strip()
            out.append({"role": "assistant", "content": (f"<think>\n{think}\n</think>\n\n" if think else "") + body})
        elif out[-1]["role"] == "user" and out[-1]["content"].startswith("<tool_response>"):
            out[-1]["content"] += f"\n<tool_response>\n{m['content']}\n</tool_response>"  # consecutive results share one turn
        else:
            out.append({"role": "user", "content": f"<tool_response>\n{m['content']}\n</tool_response>"})
    return out


def to_native(system: str, tools: list[dict], msgs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Our context -> standard OpenAI tool calling (tools field, assistant.tool_calls, role "tool"). Kept reasoning goes as reasoning_content."""
    out, ids = [{"role": "system", "content": system}], []
    for k, m in enumerate(msgs):
        if m["role"] == "assistant":
            ids = [f"call_{k}_{j}" for j in range(len(m.get("calls") or []))]
            a = {"role": "assistant", "content": m.get("content") or ""}
            if ids:
                a["tool_calls"] = [{"id": i, "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                   for i, c in zip(ids, m["calls"])]
            if m.get("reasoning"):
                a["reasoning_content"] = m["reasoning"]
            out.append(a)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": ids.pop(0) if ids else "call", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    specs = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]
    return out, specs


_NO_CONTINUE: list[bool] = []  # set once a server rejects continue_final_message


def chat_complete(prompt: str, model: str, max_tokens: int = 512, stop: list[str] | None = None, env: str = "AI",
                  temperature: float = 0, seed: int = 0, ctx: tuple | None = None, native: bool = False, sep: str = ".",
                  reasoning_effort: str = "") -> dict:
    """Drop-in for complete() on servers without /completions (fmt q35/q35think): same prompt via to_chat, and the reply is
    rebuilt as the raw text the model generated (reasoning + "</think>" + content) so prompt.parse and the agent are unchanged.
    native=True: standard tool-calling request (to_native); tool_calls come back as Qwen XML text.
    sep="__": native with every tool name written a__b in the whole request (some parsers dislike dots); mapped back on return.
    A non-empty prefill goes as a final assistant message with continue_final_message (vLLM extension)."""
    assert temperature == 0 or env != "AI", "the student / inference model must decode greedily (rules)"
    system, tools, msgs, fmt, prefill = ctx
    payload = {"model": model, "temperature": temperature, "seed": seed, "max_tokens": max_tokens,
               "chat_template_kwargs": {"enable_thinking": fmt != "q35"}}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if native:
        messages, payload["tools"] = to_native(system, tools, msgs)
        if sep != ".":
            names = sorted((t["name"] for t in tools), key=len, reverse=True)
            fwd = re.compile("|".join(map(re.escape, names)))
            back = re.compile("|".join(re.escape(n.replace(".", sep)) for n in names))
            swap = lambda o: json.loads(fwd.sub(lambda m: m.group(0).replace(".", sep), json.dumps(o, ensure_ascii=False)))
            messages, payload["tools"] = swap(messages), swap(payload["tools"])
    else:
        messages = to_chat(system, tools, msgs, fmt)
        payload["skip_special_tokens"] = False
    payload["messages"] = messages
    if prefill:
        if _NO_CONTINUE or native:  # cannot continue a partial assistant turn here: the rescue adds nothing
            return {"text": "", "finish_reason": "stop", "usage": None}
        payload |= {"messages": messages + [{"role": "assistant", "content": prefill}], "continue_final_message": True, "add_generation_prompt": False}
    try:
        out = _request("/chat/completions", payload, env)
    except urllib.error.HTTPError as e:
        if not prefill or e.code != 400:
            raise
        _NO_CONTINUE.append(True)  # e.g. "Unsupported parameter(s): `continue_final_message`"
        return {"text": "", "finish_reason": "stop", "usage": None}
    ch = out["choices"][0]
    if native and sep != ".":  # names back to a.b before parsing
        ch = json.loads(back.sub(lambda m: m.group(0).replace(sep, "."), json.dumps(ch, ensure_ascii=False)))
    reasoning = (ch["message"].get("reasoning_content") or ch["message"].get("reasoning") or "").strip("\n")
    content = ch["message"].get("content") or ""
    if content.startswith("<think>\n"):  # no reasoning parser on the server: raw text after our generation prompt
        content = content[len("<think>\n"):]
    calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")}
             for c in ch["message"].get("tool_calls") or []]  # some servers parse calls even without `tools`: put them back as XML
    if calls:
        from lifemate import prompt as P

        content = (content.strip() + "\n\n" if content.strip() else "") + P._calls_text(calls, fmt)
    text = (reasoning + "\n</think>\n\n" + content) if reasoning and content else (reasoning or content)
    fr = "stop" if ch.get("finish_reason") == "tool_calls" else ch.get("finish_reason")
    return {"text": text, "finish_reason": fr, "usage": out.get("usage")}


if __name__ == "__main__":
    ms = models()
    print("models:", ms)
    t = time.time()
    r = chat([{"role": "user", "content": "Chuyển cho mẹ 500 nghìn. Trả lời ngắn: số tiền bằng số là bao nhiêu?"}], ms[0], max_tokens=32)
    print(f"{time.time() - t:.2f}s", r.get("content"), r.get("usage"))
