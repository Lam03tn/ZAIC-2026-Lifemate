"""Argument conventions learned from the training labels: optional params the labels almost never fill on READ tools get dropped.
Write tools are never pruned, unseen tools (new apps) are left untouched.
"""
from __future__ import annotations

from collections import Counter, defaultdict

MIN_CALLS = 5
MAX_RATE = 0.2


def arg_policy(rows: list[dict], catalog_tools: dict) -> dict[str, set[str]]:
    n, used = Counter(), defaultdict(Counter)
    for r in rows:
        for c in r["label"]["tool_calls"]:
            n[c["name"]] += 1
            used[c["name"]].update(list(c["arguments"]))
    drop: dict[str, set[str]] = {}
    for name, cnt in n.items():
        if (catalog_tools.get(name) or {}).get("kind") != "read":
            continue
        spec = (catalog_tools.get(name) or {}).get("parameters") or {}
        req = set(spec.get("required") or []) | {k for g in spec.get("x-one-of") or [] for k in g}
        rare = {k for k in spec.get("properties") or {} if k not in req and cnt >= MIN_CALLS and used[name][k] / cnt < MAX_RATE}
        if rare:
            drop[name] = rare
    return drop


def prune(call: dict, drop: dict[str, set[str]]) -> dict:
    rare = drop.get(call["name"])
    if not rare:
        return call
    return {"name": call["name"], "arguments": {k: v for k, v in call["arguments"].items() if k not in rare}}


GOLD_TYPE = (("nhẫn", "ring"), ("thế giới", "world"))  # else "sjc"


def fill_gold_type(call: dict, text: str) -> dict:
    """gold_price.get_price without a type: fill it from the user's words."""
    if call["name"] != "gold_price.get_price" or call["arguments"].get("type"):
        return call
    t = text.lower()
    return {**call, "arguments": {**call["arguments"], "type": next((v for k, v in GOLD_TYPE if k in t), "sjc")}}


if __name__ == "__main__":
    tools = {"a.list": {"kind": "read", "parameters": {"properties": {"room": {}, "q": {}}, "required": []}}}
    rows = [{"label": {"tool_calls": [{"name": "a.list", "arguments": {"q": 1}}]}}] * 9 + [{"label": {"tool_calls": [{"name": "a.list", "arguments": {"room": "x", "q": 1}}]}}]
    d = arg_policy(rows, tools)
    assert d == {"a.list": {"room"}} and prune({"name": "a.list", "arguments": {"room": "k", "q": 2}}, d) == {"name": "a.list", "arguments": {"q": 2}}
    assert fill_gold_type({"name": "gold_price.get_price", "arguments": {}}, "giá vàng Nhẫn") == {"name": "gold_price.get_price", "arguments": {"type": "ring"}}
    assert fill_gold_type({"name": "gold_price.get_price", "arguments": {"type": "world"}}, "sjc")["arguments"] == {"type": "world"}
    print("ok")
