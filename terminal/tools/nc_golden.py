#!/usr/bin/env python3
"""NemoChonk teacher-forced quality against the original weights, for `ncx golden --teacher-dir`.

The reference is terminal/ref/nemochonk_ref.py on the official BF16 + MXFP4 safetensors (CPU, fp32). It writes, per
prompt position, the next token's log-probability and its 64 most likely tokens (`--score-out`). This tool turns that
into ncx's teacher files, turns ncx's `golden` output back into the same table, and compares the two with
quant_quality.py (top-1 agreement, mean / p99 KL over the reference's top 64, perplexity).

    python tools/nc_golden.py ids --tekken MODEL/tekken.json --out set.nc.ids.json [--seg-tokens 1000]
        BOS + the plain-text encoding of each segment of data/quant_quality/v1, cut to --seg-tokens (mistral_common).
    python ref/nemochonk_ref.py --model MODEL --prompts PROMPTS.json --score-out REF.tsv
        PROMPTS.json from `nc_golden.py prompts set.nc.ids.json PROMPTS.json`; REF.tsv.seg.json is written beside it.
    python tools/nc_golden.py teacher REF.tsv set.nc.ids.json TEACHER_DIR
        TEACHER_DIR/prompts.json and one <segment>.tids.bin per segment: int32 n, n token ids, n x 64 teacher ids
        (the reference's top 64 at each position; the next token takes the last slot when it is not among them, and
        <segment>.dropped.json records the token it replaced).
    strata-nemochonk golden --model PACK --prompts TEACHER_DIR/prompts.json --teacher-dir TEACHER_DIR --out GOLDEN_DIR
    python tools/nc_golden.py score GOLDEN_DIR TEACHER_DIR RUN.tsv
        ncx's log-probabilities at the teacher ids, in quant_quality.py's RUN.tsv format (+ RUN.tsv.seg.json).
    python tools/quant_quality.py compare REF.tsv RUN.tsv

KL is over the reference's top 64 (as quant_quality.py does for every engine), not the full vocabulary. Where the next
token is not among the reference's top 64 it takes the 64th slot of the teacher ids (ncx returns logits only at the
teacher ids), and `score` puts the reference's 64th token back from ncx's own top 64. Where ncx does not have that
token in its top 64 either, quant_quality.py uses the run's lowest listed log-prob for it.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quant_quality as QQ  # noqa: E402

BOS = 1
TOPK = 64
REC = 4 * (1 + 3 * TOPK)  # golden record: lse, top-64 ids, top-64 logits, logits at the teacher ids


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
    json.dump({"version": "v1", "tokenizer": "tekken", "seg_tokens": a.seg_tokens, "segments": segs},
              open(a.out, "w"))
    print(f"{a.out}: {len(segs)} segments x {a.seg_tokens} tokens")
    return 0


def cmd_prompts(a) -> int:
    segs = json.load(open(a.ids))["segments"]
    json.dump([{"name": s["name"], "tokens": s["ids"]} for s in segs], open(a.out, "w"))
    return 0


def read_ref_rows(ref: str) -> dict:
    rows = open(ref).read().splitlines()
    out = {}
    for s in json.load(open(ref + ".seg.json"))["segments"]:
        d = {}
        for line in rows[s["first_line"]:s["end_line"]]:
            f = line.split("\t")
            d[int(f[0])] = (int(f[1]), [int(z.split(":")[0]) for z in f[8:8 + TOPK]])
        out[s["name"]] = d
    return out


def cmd_teacher(a) -> int:
    ref = read_ref_rows(a.ref)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = []
    for s in json.load(open(a.ids))["segments"]:
        name, ids = s["name"], s["ids"]
        rows = ref.get(name)
        if rows is None:
            raise SystemExit(f"{a.ref} has no segment {name}")
        n = len(ids)
        teach = [[0] * TOPK for _ in range(n)]
        dropped = {}  # position -> the reference's 64th token, where the next token took its slot
        for p, (tgt, top) in rows.items():
            if p + 1 >= n or ids[p + 1] != tgt:
                raise SystemExit(f"{name} pos {p}: reference target {tgt} is not the set's next token (not the same text)")
            if len(top) != TOPK:
                raise SystemExit(f"{name} pos {p}: {len(top)} reference tokens, need {TOPK}")
            if tgt not in top:
                dropped[p] = top[TOPK - 1]
                top = top[:TOPK - 1] + [tgt]
            teach[p] = top
        with open(out / f"{name}.tids.bin", "wb") as fo:
            fo.write(struct.pack("<i", n))
            fo.write(struct.pack(f"<{n}i", *ids))
            for t in teach:
                fo.write(struct.pack(f"<{TOPK}i", *t))
        (out / f"{name}.dropped.json").write_text(json.dumps(dropped))
        prompts.append({"id": name, "ids": ids})
    json.dump(prompts, open(out / "prompts.json", "w"))
    print(f"{out}: {len(prompts)} teacher files")
    return 0


def cmd_score(a) -> int:
    gd, td = pathlib.Path(a.golden), pathlib.Path(a.teacher)
    segs, line = [], 0
    with open(a.out, "w") as fo:
        for p in json.load(open(td / "prompts.json")):
            name, ids = p["id"], p["ids"]
            tb = (td / f"{name}.tids.bin").read_bytes()
            n = struct.unpack_from("<i", tb)[0]
            teach = struct.unpack_from(f"<{n * TOPK}i", tb, 4 + 4 * n)
            gb = (gd / f"{name}.bin").read_bytes()
            gn = struct.unpack_from("<i", gb)[0]
            if not (gn == n == len(ids)) or len(gb) != 4 + n * REC:
                raise SystemExit(f"{name}: golden has {gn} positions / {len(gb)} bytes, teacher {n}, prompt {len(ids)}")
            dropped = {int(k): v for k, v in json.loads((td / f"{name}.dropped.json").read_text()).items()}
            first = line
            for q in range(n - 1):
                o = 4 + q * REC
                lse = struct.unpack_from("<f", gb, o)[0]
                tids = struct.unpack_from(f"<{TOPK}i", gb, o + 4)
                tvals = struct.unpack_from(f"<{TOPK}f", gb, o + 4 + 4 * TOPK)
                tat = struct.unpack_from(f"<{TOPK}f", gb, o + 4 + 8 * TOPK)
                am, lp_am = tids[0], tvals[0] - lse
                tch = list(teach[q * TOPK:(q + 1) * TOPK])
                tgt = ids[q + 1]
                lp_t = tat[tch.index(tgt)] - lse
                vals = list(tat)
                d = dropped.get(q)
                if d is not None and d in tids:
                    # the next token took the reference's 64th slot: put that token back from ncx's own top 64, so the
                    # KL is over the reference's 64 tokens (the next token's log-prob is in field 3 either way)
                    tch[TOPK - 1], vals[TOPK - 1] = d, tvals[tids.index(d)]
                pairs = "\t".join(f"{i}:{v - lse:.6f}" for i, v in zip(tch, vals))
                fo.write(f"{q}\t{tgt}\t{lp_t:.6f}\t{am}\t{lp_am:.6f}\t{int(am == tgt)}\t{lp_t:.6f}\t{lp_t:.6f}\t{pairs}\n")
                line += 1
            segs.append({"name": name, "first_line": first, "end_line": line})
    json.dump({"segments": segs}, open(a.out + ".seg.json", "w"))
    print(f"{a.out}: {line} rows")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--tekken", required=True)
    p.add_argument("--set", default=str(HERE.parent / "data" / "quant_quality" / "v1"))
    p.add_argument("--out", required=True)
    p.add_argument("--seg-tokens", type=int, default=1000)
    p.set_defaults(fn=cmd_ids)
    p = sub.add_parser("prompts")
    p.add_argument("ids")
    p.add_argument("out")
    p.set_defaults(fn=cmd_prompts)
    p = sub.add_parser("teacher")
    p.add_argument("ref")
    p.add_argument("ids")
    p.add_argument("out")
    p.set_defaults(fn=cmd_teacher)
    p = sub.add_parser("score")
    p.add_argument("golden")
    p.add_argument("teacher")
    p.add_argument("out")
    p.set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
