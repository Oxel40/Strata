#!/usr/bin/env python3
"""Speed cells for a running NemoChonk HTTP server, the same work as the factory's QFN engine bench.

    python tools/nc_speed_cells.py --port 8091 --corpus DIR [--out speed.jsonl] [--cells short,4k,32k] [--temps 0,1]

The cells are those of ~/.cache/factory-steer/enginebench/bench.py (2026-12-01): `short` (a one-line coding request,
400 tokens out, 3 reps), `4k` (13,500 chars of llama.cpp `src/*.cpp` + "Summarize ...", 256 out, 3 reps) and `32k`
(108,000 chars, 256 out, 1 rep), plus the long-context cells `64k`, `128k`, `256k`, `512k`, `700k` and `1m` (216,000
to 3,150,000 chars; `1m` reads on into src/models/; not run by default), each greedy and with the production sampler (T 1.0, top-p 0.95, top-k 20). A
nonce line makes every prompt unique, so nothing comes from the prefix cache. Prefill and decode tok/s are the
server's own `timings`. Never point it at port 8080.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
import urllib.request

CELLS = {"short": (0, 400, 3), "4k": (13500, 256, 3), "32k": (108000, 256, 1),
         # not factory cells: long-context checks (about 62K, 121K, 246K, 490K and 700K tokens; the server needs --ctx 131072 / 262144 / 524288 / 1048576)
         "64k": (216000, 256, 1), "128k": (440000, 256, 1), "256k": (880000, 256, 1), "512k": (1800000, 256, 1), "700k": (2500000, 256, 1),
         "1m": (3150000, 256, 1)}
SAMPLE_PROD = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


def corpus_text(d: str, n: int) -> str:
    parts, total = [], 0
    top = sorted(glob.glob(os.path.join(d, "*.cpp")))
    # then the subfolders (llama.cpp's src/models/), for the 1m cell; the smaller cells end before them
    sub = sorted(f for f in glob.glob(os.path.join(d, "**", "*.cpp"), recursive=True) if os.path.dirname(f) != d.rstrip("/"))
    for f in top + sub:
        s = open(f, errors="replace").read()
        parts.append("// file: %s\n%s" % (os.path.basename(f), s))
        total += len(s)
        if total > n:
            break
    return "".join(parts)[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--corpus", required=True, help="a folder of .cpp files (llama.cpp's src/)")
    ap.add_argument("--cells", default="short,4k,32k")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--reps", type=int, default=0, help="override the reps of every cell")
    ap.add_argument("--label", default="nano")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.port == 8080:
        raise SystemExit("port 8080 is the factory's server")
    url = "http://127.0.0.1:%d/v1/chat/completions" % a.port
    rows = []
    for cell in a.cells.split(","):
        chars, gen, reps = CELLS[cell]
        reps = a.reps or reps
        for temp in (float(t) for t in a.temps.split(",")):
            for k in range(reps):
                nonce = "[run %s %s t%.1f k%d %d]\n" % (a.label, cell, temp, k, time.time_ns())
                q = nonce + ("Write a Python function that parses a CSV file into a list of dicts, with tests."
                             if cell == "short" else
                             corpus_text(a.corpus, chars) + "\n\nSummarize what the code above does, file by file.")
                body = {"model": "x", "messages": [{"role": "user", "content": q}], "max_tokens": gen,
                        "stream": False, "seed": k + 1, "cache_prompt": False,
                        **({"temperature": 0.0} if temp == 0 else SAMPLE_PROD)}
                t0 = time.time()
                req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=7200) as r:
                    d = json.loads(r.read())
                tm = d.get("timings") or {}
                row = {"label": a.label, "cell": cell, "temp": temp, "rep": k, "wall_s": round(time.time() - t0, 2),
                       "prompt_n": tm.get("prompt_n"), "prompt_tps": round(tm.get("prompt_per_second", 0), 1),
                       "pred_n": tm.get("predicted_n"), "pred_tps": round(tm.get("predicted_per_second", 0), 1),
                       "vram_hit_pct": round(tm.get("vram_hit_pct", 0), 1),
                       "mtp_accept_pct": round(tm.get("mtp_accept_pct", 0), 1)}
                rows.append(row)
                print(json.dumps(row), flush=True)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
    print("\n| cell | temp | n | prompt tokens | prompt tok/s | decode tok/s |")
    print("|---|---|---|---:|---:|---:|")
    for cell in a.cells.split(","):
        for temp in (float(t) for t in a.temps.split(",")):
            rs = [r for r in rows if r["cell"] == cell and r["temp"] == temp]
            if rs:
                print("| %s | %.1f | %d | %d | %.0f | %.1f |" % (
                    cell, temp, len(rs), rs[0]["prompt_n"] or 0, statistics.median(r["prompt_tps"] for r in rs),
                    statistics.median(r["pred_tps"] for r in rs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
