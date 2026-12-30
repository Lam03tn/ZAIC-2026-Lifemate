"""In-context vocabulary for the Whisper decoder prompt. Only sample input is used: user_profile strings, the installed apps'
Vietnamese names, capitalised / digit tokens of their tool schemas, and the assistant turns before the clip.
"""
import json
import re
from difflib import SequenceMatcher

LATIN = re.compile(r"(?<![\w])[A-Za-z][A-Za-z0-9]+(?![\w])")  # ASCII words; kept if they hold a digit or >= 2 capitals (SJC, RON95, VTV3)
PROMPT_TOK = 200  # Whisper decoder 448 = prompt + 4 start tokens + max_new_tokens 220 -> <= 223; OpenAI trained prompts <= 223
ID = re.compile(r"^[a-z]+_\d+$|^\d{4}-\d{2}-\d{2}|^\d{1,2}:\d{2}$|^https?:")


def leaves(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)


def vocab_items(row: dict, cat: dict, apps: dict, clip: str | None = None) -> list[str]:
    """Low -> high priority. clip given: + the assistant turns before that clip's user turn (all of them for the final turn)."""
    ia = row["context"].get("installed_apps", {})
    schema = json.dumps([cat[t] for a in ia.values() for t in a.get("tools", []) if t in cat], ensure_ascii=False)
    words = sorted({w for w in LATIN.findall(schema) if re.search(r"\d|[A-Z].*[A-Z]", w)} - {"ISO", "YYYY", "MM", "DD", "HH", "VND", "ID", "URL"})
    words += [apps[a]["name_vi"] for a in ia if a in apps]
    words += [str(v) for v in row["context"].get("user_profile", {}).values() if isinstance(v, str)]
    if clip:
        hist = row["history"] if isinstance(row["history"], list) else []
        stop = next((k for k, t in enumerate(hist) if t.get("role") == "user" and t.get("audio") == clip), len(hist))
        for t in hist[:stop]:
            if t.get("role") == "assistant":
                words += [v for v in leaves([t.get("text", "") if len(t.get("text") or "") <= 80 else "", t.get("tool_results", [])])
                          if 2 <= len(v) <= 40 and re.search(r"[^\W\d_]", v) and not ID.search(v) and not re.fullmatch(r"[a-z_]+", v)]
    out = {}
    for w in words:  # dedupe, the later (more relevant) position wins
        out.pop(w.lower(), None)
        out[w.lower()] = w
    return list(out.values())


def fit(items: list[str], proc) -> str:
    while items and len(proc.get_prompt_ids(", ".join(items))) > PROMPT_TOK:
        items = items[1:]
    return ", ".join(items)


def names(results) -> list[str]:
    """Name-like string leaves of tool results (2-40 chars, a letter, not an id/date/code; spaced or capitalised): the second
    Whisper pass's extra vocabulary."""
    return list(dict.fromkeys(v for v in leaves(results) if 2 <= len(v) <= 40 and any(ch.isalpha() for ch in v) and not ID.search(v)
                              and (" " in v or not v.islower())))


def closeness(cand: str, text: str) -> float:
    """Best match of `cand` against any same-length word window of `text` (lowercase): ranks names() by how close the first pass heard them."""
    c, w = cand.lower(), text.lower().split()
    n = max(1, len(c.split()))
    return max((SequenceMatcher(None, c, " ".join(w[i:i + n])).ratio() for i in range(max(1, len(w) - n + 1))), default=0.0)
