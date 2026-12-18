#!/usr/bin/env python3
"""Check strata-nemochonk's `--serve` line protocol on the real model (PLAN.md M3).

    python tools/nc_serve_check.py --exe strata-nemochonk --model DIR --prompts prompts.json --dumps ENGINE_DUMPS
                                   [--gen 32] [-- ENGINE_ARGS]

Sends greedy `GEN` requests in an order that exercises prefix reuse (the same prompt twice, another prompt in
between, the first again) and checks:
- every repeat gives the same tokens as the first answer to that prompt;
- the tokens equal the `greedy` tap of a fresh `--ids` run (ENGINE_DUMPS/<name>, from tools/nc_engine_dumps.py);
- the `toolcall` prompt's answer decodes (mistral_common, if importable) to a [TOOL_CALLS]name[ARGS]{json} call.
Exit 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
from nc_taps import TapDump  # noqa: E402


def gen(proc, ids: list[int], n: int) -> tuple[list[int], str]:
    proc.stdin.write(f"GEN {n} temperature=0 {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    toks, done = [], ""
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DONE") or line.startswith("ERR"):
            done = line
            break
    return toks, done


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args(argv)
    prompts = {p["name"]: p["tokens"] for p in json.loads(pathlib.Path(a.prompts).read_text())}
    order = ["capital", "capital", "toolcall", "capital", "code", "toolcall"]
    env = dict(os.environ)
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    proc = subprocess.Popen([a.exe, "--model", a.model, "--serve", "--expert-profile", "off", "--ctx", "8192", *extra],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    first: dict[str, list[int]] = {}
    ok = True
    for name in order:
        toks, done = gen(proc, prompts[name], a.gen)
        if name in first:
            same = toks == first[name]
            ok &= same
            at = next((i for i, (x, y) in enumerate(zip(toks, first[name])) if x != y), None)
            print(f"{name:9s} repeat: {'same' if same else f'DIFFERENT from token {at}'} ({done})")
            continue
        first[name] = toks
        g = TapDump(pathlib.Path(a.dumps) / name).get("greedy").reshape(-1).tolist()[:a.gen]
        n = min(len(g), len(toks))
        same = toks[:n] == g[:n]
        ok &= same
        if not same:
            print(f"{name:9s}         first difference at token {next(i for i in range(n) if toks[i] != g[i])}")
        print(f"{name:9s} first:  {'equals' if same else 'DIFFERS FROM'} the --ids run's greedy tokens ({n} compared; {done})")
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=120)
    try:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        tok = MistralTokenizer.from_file(str(pathlib.Path(a.model) / "tekken.json")).instruct_tokenizer.tokenizer
        text = tok.decode(first["toolcall"], special_token_policy=SpecialTokenPolicy.KEEP)
        print("toolcall text:", repr(text[-300:]))
        call = "[TOOL_CALLS]" in text and "[ARGS]" in text
        if call:
            args = text.split("[ARGS]", 1)[1].split("</s>")[0]
            try:
                json.loads(args)
                print("toolcall: [TOOL_CALLS]...[ARGS] with valid JSON")
            except ValueError:
                print("toolcall: [ARGS] is not complete JSON within the generated tokens:", repr(args[:200]))
        else:
            print("toolcall: no [TOOL_CALLS]/[ARGS] in the answer")
            ok = False
    except ImportError:
        print("mistral_common not importable: toolcall text not decoded")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
