#!/usr/bin/env python3
"""Full-vocabulary teacher-forced comparison of two runs: KL divergence over every token of the vocabulary, top-1 and
top-5 agreement, high-confidence flips and perplexity, per position and in aggregate.

A run is one of:
  RUN.tsv   strata-nemochonk --score IN RUN.tsv --score-full RUN.tsv.lp16 (the .lp16 file must sit next to the TSV):
            the TSV gives each row's position and target, the .lp16 file its full log-softmax (fp16).
  FILE.kld  a "_logits_" file of an outside evaluator (llama-perplexity --kl-divergence-base): its token windows and,
            for the second half of each window, every token's log-probability (16-bit, floored 16 nats below the top).

    python tools/nc_full_kl.py prompts FILE.kld IN.txt [--bos 1]   # the .kld file's windows as --score input
    python tools/nc_full_kl.py compare REF TEST [--first N] [--json OUT.json]

compare pairs the rows of REF and TEST in order and refuses to go on if their targets differ. With a .kld file on
either side, only the positions that file scored are used (its second halves). KL is KL(REF || TEST) in nats, summed
over the tokens whose REF log-probability is above -16, with both rows as stored (no renormalization): the convention
of llama-perplexity --kl-divergence, so its numbers and these mean the same thing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KLD_MAGIC = b"_logits_"
LP16_MAGIC = b"NCLP16\0\0"
KL_CUT = -16.0    # REF tokens at or below this log-probability are left out of the KL sum, as llama-perplexity does


@dataclass
class Run:
    """Rows of log-probabilities in order, each with its window, position and target."""
    path: Path
    kind: str                 # "engine" or "kld"
    vocab: int
    seg: np.ndarray           # window / segment index per row
    pos: np.ndarray           # position in its window (the row predicts the token at pos + 1)
    tgt: np.ndarray
    first: int | None         # kld: the first scored position of each window
    rows: np.ndarray          # engine: (n, V) fp16; kld: (n, nv) uint16

    def logprobs(self, i: int) -> np.ndarray:
        if self.kind == "engine":
            return self.rows[i].astype(np.float64)
        r = self.rows[i]
        scale, min_lp = np.frombuffer(r[:4].tobytes(), dtype=np.float32)
        q = r[4:4 + self.vocab].astype(np.float64)
        return float(min_lp) + float(scale) * q


def read_kld(path: Path) -> tuple[int, int, int, np.ndarray, int]:
    with open(path, "rb") as f:
        if f.read(8) != KLD_MAGIC:
            raise SystemExit(f"{path}: not a _logits_ file")
        n_ctx, n_vocab, n_chunk = (int(x) for x in np.frombuffer(f.read(12), dtype=np.int32))
        toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).copy()
    hdr = 8 + 12 + 4 * n_ctx * n_chunk
    return n_ctx, n_vocab, n_chunk, toks, hdr


def load_run(path: Path) -> Run:
    with open(path, "rb") as f:
        is_kld = f.read(8) == KLD_MAGIC
    if is_kld:
        n_ctx, V, n_chunk, toks, hdr = read_kld(path)
        first = n_ctx // 2
        per = n_ctx - 1 - first
        nv = 2 * ((V + 1) // 2) + 4
        n = n_chunk * per
        need = hdr + 2 * nv * n
        if path.stat().st_size != need:
            raise SystemExit(f"{path}: {path.stat().st_size} bytes, expected {need} for {n_chunk} windows of {n_ctx}")
        rows = np.memmap(path, dtype=np.uint16, mode="r", offset=hdr, shape=(n, nv))
        seg = np.repeat(np.arange(n_chunk), per)
        pos = np.tile(np.arange(first, n_ctx - 1), n_chunk)
        tgt = toks.reshape(n_chunk, n_ctx)[:, first + 1:].reshape(-1)
        return Run(path, "kld", V, seg, pos, tgt, first, rows)
    lp16 = Path(str(path) + ".lp16")
    if not lp16.exists():
        raise SystemExit(f"{path}: no {lp16.name} next to it (run --score with --score-full {lp16.name})")
    pos, tgt = [], []
    for line in path.read_text().splitlines():
        if line.strip():
            c = line.split("\t", 2)
            pos.append(int(c[0]))
            tgt.append(int(c[1]))
    seg_json = json.loads(Path(str(path) + ".seg.json").read_text())["segments"]
    seg = np.zeros(len(pos), dtype=np.int64)
    for k, s in enumerate(seg_json):
        seg[s["first_line"]:s["end_line"]] = k
    with open(lp16, "rb") as f:
        if f.read(8) != LP16_MAGIC:
            raise SystemExit(f"{lp16}: not an NCLP16 file")
        V = int(np.frombuffer(f.read(8), dtype=np.int32)[0])
    n = len(pos)
    if lp16.stat().st_size != 16 + 2 * V * n:
        raise SystemExit(f"{lp16}: {lp16.stat().st_size} bytes, expected {16 + 2 * V * n} for {n} rows of {V}")
    rows = np.memmap(lp16, dtype=np.float16, mode="r", offset=16, shape=(n, V))
    return Run(path, "engine", V, seg, np.array(pos), np.array(tgt), None, rows)


def select(run: Run, first: int) -> np.ndarray:
    return np.nonzero(run.pos >= first)[0]


def compare(ref: Run, test: Run, first: int | None) -> dict:
    if ref.vocab != test.vocab:
        raise SystemExit(f"vocabulary sizes differ: {ref.vocab} vs {test.vocab}")
    kf = [r.first for r in (ref, test) if r.kind == "kld"]
    if first is None:
        first = max(kf) if kf else 0
    ia, ib = select(ref, first), select(test, first)
    if len(ia) != len(ib):
        raise SystemExit(f"{len(ia)} rows in REF vs {len(ib)} in TEST at positions >= {first}")
    if not np.array_equal(ref.tgt[ia], test.tgt[ib]) or not np.array_equal(ref.pos[ia], test.pos[ib]):
        bad = int(np.argmax((ref.tgt[ia] != test.tgt[ib]) | (ref.pos[ia] != test.pos[ib])))
        raise SystemExit(f"REF and TEST differ at row {bad}: position {ref.pos[ia][bad]}/{test.pos[ib][bad]}, "
                         f"target {ref.tgt[ia][bad]}/{test.tgt[ib][bad]} (not the same text?)")
    n = len(ia)
    kl = np.empty(n)
    lpr_t, lpt_t = np.empty(n), np.empty(n)
    top1 = np.zeros(n, dtype=bool)
    top5 = np.zeros(n, dtype=bool)
    conf = np.zeros(n, dtype=bool)
    for k in range(n):
        a = ref.logprobs(int(ia[k]))
        b = test.logprobs(int(ib[k]))
        pa = np.exp(a)
        m = a > KL_CUT
        kl[k] = float(np.dot(pa[m], a[m] - b[m]))
        t = int(ref.tgt[ia[k]])
        lpr_t[k], lpt_t[k] = a[t], b[t]
        am = int(np.argmax(a))
        top1[k] = am == int(np.argmax(b))
        top5[k] = am in np.argpartition(b, -5)[-5:]
        conf[k] = pa[am] >= 0.9
    segs = ref.seg[ia]
    per_seg = {int(s): float(kl[segs == s].mean()) for s in np.unique(segs)}
    return {
        "ref": str(ref.path), "test": str(test.path), "positions": n, "first_position": first,
        "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
        "kl_p90": float(np.percentile(kl, 90)), "kl_p99": float(np.percentile(kl, 99)), "kl_max": float(kl.max()),
        "top1": float(top1.mean()), "top5": float(top5.mean()),
        "confident": int(conf.sum()), "confident_flips": int((conf & ~top1).sum()),
        "ppl_ref": float(math.exp(-lpr_t.mean())), "ppl_test": float(math.exp(-lpt_t.mean())),
        "kl_mean_per_segment": per_seg,
    }


def cmd_prompts(a: argparse.Namespace) -> int:
    n_ctx, V, n_chunk, toks, _ = read_kld(Path(a.kld))
    w = toks.reshape(n_chunk, n_ctx).copy()
    w[:, 0] = a.bos                     # the evaluator puts BOS at the start of every window
    with open(a.out, "w") as f:
        for c in range(n_chunk):
            f.write(f"w{c}\t" + ",".join(str(int(x)) for x in w[c]) + "\n")
    print(f"{n_chunk} windows of {n_ctx} tokens (vocabulary {V}); scored positions {n_ctx // 2}..{n_ctx - 2} -> {a.out}")
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    r = compare(load_run(Path(a.ref)), load_run(Path(a.test)), a.first)
    print(f"REF  {r['ref']}\nTEST {r['test']}")
    print(f"positions {r['positions']} (from position {r['first_position']})")
    print(f"KL mean {r['kl_mean']:.6f}  median {r['kl_median']:.6f}  p90 {r['kl_p90']:.6f}  p99 {r['kl_p99']:.6f}  "
          f"max {r['kl_max']:.4f}")
    print(f"top-1 {100 * r['top1']:.2f} %  top-5 {100 * r['top5']:.2f} %  "
          f"confident flips {r['confident_flips']} / {r['confident']} (REF p >= 0.9)")
    print(f"PPL REF {r['ppl_ref']:.4f}  TEST {r['ppl_test']:.4f}")
    print("KL mean per window: " + ", ".join(f"{k}: {v:.6f}" for k, v in r["kl_mean_per_segment"].items()))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    pr = sp.add_parser("prompts", help="write a .kld file's windows as --score input")
    pr.add_argument("kld")
    pr.add_argument("out")
    pr.add_argument("--bos", type=int, default=1)
    pr.set_defaults(fn=cmd_prompts)
    cp = sp.add_parser("compare", help="full-vocabulary KL, top-1/top-5, flips and PPL of TEST against REF")
    cp.add_argument("ref")
    cp.add_argument("test")
    cp.add_argument("--first", type=int, default=None, help="first position to score (default: the .kld file's)")
    cp.add_argument("--json", default=None)
    cp.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
