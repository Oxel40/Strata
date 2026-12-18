"""Run strata-nemochonk once per prompt of a prompt set and write its parity taps next to the reference's.

    python terminal/tools/nc_engine_dumps.py --engine build-nc/strata-nemochonk --model MODEL \\
        --prompts prompts.json --out dumps/eng --gen 64 --rows 64 [-- extra engine args]

Each prompt gets OUT/<name> (nc-taps-1), the same layout as `nemochonk_ref.py --prompts --out`, so
`nc_compare.py REF OUT` compares them prompt by prompt. Runs with HIP_VISIBLE_DEVICES=0 (CLAUDE.md) unless it is set,
and with `--expert-profile off` so the engine writes nothing into the model folder.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--rows", type=int, default=64, help="taps of the last N prompt positions (0 = all)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--only", help="comma-separated prompt names")
    a = ap.parse_args(argv)
    env = dict(os.environ)
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    prompts = json.loads(pathlib.Path(a.prompts).read_text())
    only = set(a.only.split(",")) if a.only else None
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for p in prompts:
        if only and p["name"] not in only:
            continue
        d = out / p["name"]
        cmd = [a.engine, "--model", a.model, "--ids", ",".join(map(str, p["tokens"])), "--gen", str(a.gen),
               "--ctx", str(a.ctx), "--expert-profile", "off", "--dump-taps", str(d)]
        if a.rows:
            cmd += ["--dump-rows", str(a.rows)]
        cmd += extra
        t0 = time.time()
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / f"{p['name']}.log").write_text(r.stdout)
        print(f"{p['name']:10s} {len(p['tokens']):5d} tokens  exit {r.returncode}  {time.time() - t0:6.1f}s", flush=True)
        failed += r.returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
