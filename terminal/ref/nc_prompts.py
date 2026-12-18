"""The NemoChonk parity prompt set (PLAN.md M2), tokenized with mistral_common so tokenizer errors stay separate.

    python terminal/ref/nc_prompts.py --tekken MODEL/tekken.json --out prompts.json

Writes a JSON list of {"name", "kind", "tokens"} for `nemochonk_ref.py --prompts` and the engine's `--ids`, and prints
the set's sha256 (of the JSON text) to record with every result (CLAUDE.md rule 7). The long prompt is built from
this repo's docs, so it needs no download; it is cut to LONG_TOKENS tokens so the DSA indexer (top-2048) is active.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
LONG_TOKENS = 2600

SHORT = [
    ("capital", "The capital of France is"),
    ("count", "1, 2, 3, 4, 5,"),
    ("story", "Once upon a time, in a small village by the sea, there lived"),
    ("science", "Photosynthesis is the process by which plants"),
    ("french", "La tour Eiffel a été construite en"),
    ("math", "Question: What is 17 times 23? Answer:"),
]
CHINESE = ("chinese", "长城是中国古代的军事防御工程，它的历史可以追溯到")
CODE = ("code", "def quicksort(xs: list[int]) -> list[int]:\n    \"\"\"Sort a list of integers.\"\"\"\n")


def long_text() -> str:
    parts = []
    for name in ("docs/AMD_HIP.md", "AGENTS.md", ".github/CONTRIBUTING.md", "README.md"):
        p = REPO / name
        if p.exists():
            parts.append(p.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def build(tekken: str) -> list[dict]:
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, Tool
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    mt = MistralTokenizer.from_file(tekken)
    raw = mt.instruct_tokenizer.tokenizer

    def text(s: str) -> list[int]:
        return raw.encode(s, bos=True, eos=False)

    out = [{"name": n, "kind": "text", "tokens": text(s)} for n, s in SHORT]
    tool = Tool(function=Function(
        name="get_weather", description="Get the current weather for a city.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))
    chat = mt.encode_chat_completion(ChatCompletionRequest(
        messages=[UserMessage(content="What is the weather in Stockholm right now?")], tools=[tool]))
    out.append({"name": "toolcall", "kind": "chat", "tokens": list(chat.tokens)})
    toks = text(long_text())
    if len(toks) < LONG_TOKENS:
        raise SystemExit(f"long prompt has only {len(toks)} tokens")
    out.append({"name": "long", "kind": "text", "tokens": toks[:LONG_TOKENS]})
    out.append({"name": CHINESE[0], "kind": "text", "tokens": text(CHINESE[1])})
    out.append({"name": CODE[0], "kind": "text", "tokens": text(CODE[1])})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    prompts = build(a.tekken)
    js = json.dumps(prompts, separators=(",", ":"))
    pathlib.Path(a.out).write_text(js)
    for p in prompts:
        print(f"{p['name']:10s} {p['kind']:5s} {len(p['tokens']):5d} tokens")
    print("sha256", hashlib.sha256(js.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
