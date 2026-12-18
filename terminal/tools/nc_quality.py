#!/usr/bin/env python3
"""NemoChonk quant quality: teacher-forced top-1 agreement and KL of one engine run against another, on the fixed
text set of tools/quant_quality.py (data/quant_quality/v1), tokenized with the model's Tekken tokenizer.

    python tools/nc_quality.py ids --tekken MODEL/tekken.json --out set.nc.ids.json [--seg-tokens 1000]
        BOS + the plain-text encoding of each segment (the agent transcript's Qwen chat tags stay text), cut to
        --seg-tokens.  Needs mistral_common (the llama.cpp converter venv has it).
    python tools/nc_quality.py run --exe strata-nemochonk --model DIR_OR_GGUF --ids set.nc.ids.json --out RUN.tsv [-- ARGS]
        one `strata-nemochonk --score` run (each segment from a reset state; ARGS go to the engine as they are).
        RUN.tsv + RUN.tsv.seg.json in quant_quality.py's format.
    python tools/nc_quality.py compare REF.tsv RUN.tsv [...]
        quant_quality.py's comparison: top-1 agreement, mean / p99 KL(REF || RUN) over REF's 64 most likely tokens,
        and the perplexity of the text under each.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quant_quality as QQ  # noqa: E402

BOS = 1


def cmd_ids(a) -> int:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    raw = MistralTokenizer.from_file(a.tekken).instruct_tokenizer.tokenizer
    segs = []
    for name in QQ.SEGMENTS:
        text = (pathlib.Path(a.set) / f"{name}.txt").read_text(encoding="utf-8")
        ids = [BOS] + list(raw.encode(text, bos=False, eos=False))
        if len(ids) < a.seg_tokens:
            raise SystemExit(f"{name}: only {len(ids)} tokens (< {a.seg_tokens})")
        segs.append({"name": name, "ids": ids[:a.seg_tokens]})
        print(f"{name}: {len(ids)} tokens, kept {a.seg_tokens}")
    pathlib.Path(a.out).write_text(json.dumps({"version": pathlib.Path(a.set).name, "tokenizer": "tekken",
                                               "seg_tokens": a.seg_tokens, "segments": segs}))
    print(f"wrote {a.out}")
    return 0


def cmd_run(a, extra: list[str]) -> int:
    segs = json.loads(pathlib.Path(a.ids).read_text())["segments"]
    inp = pathlib.Path(a.out + ".in")
    inp.write_text("".join(f"{s['name']}\t{','.join(map(str, s['ids']))}\n" for s in segs))
    cmd = [a.exe, "--model", a.model, "--expert-profile", "off", "--ctx", str(max(len(s["ids"]) for s in segs) + 16),
           *extra, "--score", str(inp), a.out]
    print(" ".join(cmd), flush=True)
    env = dict(os.environ)
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    r = subprocess.run(cmd, env=env)
    inp.unlink(missing_ok=True)
    return r.returncode


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--tekken", required=True)
    p.add_argument("--set", default=str(QQ.SET_DIR))
    p.add_argument("--seg-tokens", type=int, default=1000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--exe", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("ref")
    p.add_argument("runs", nargs="+")
    p.add_argument("--segments", action="store_true")
    p.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "ids":
        return cmd_ids(a)
    if a.cmd == "run":
        return cmd_run(a, extra)
    return QQ.cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
