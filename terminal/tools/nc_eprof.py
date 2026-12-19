#!/usr/bin/env python3
"""NemoChonk expert profiles and an offline VRAM hit-rate simulator (PLAN.md M4).

    python tools/nc_eprof.py from-imatrix IMATRIX.gguf OUT.eprof
        The routing counts llama-imatrix keeps per expert (`blk.N.ffn_up_exps.weight.counts`) as an
        `--expert-profile` file (NCEPROF1: magic, n_moe_layers u32, n_experts u32, u64 counts, MoE blocks in order).
    python tools/nc_eprof.py sim --trace DUMP --profile P.eprof --slots 91,116 [--promote 3]
        Replays the `blk.N.topk_ids` taps of a dump (strata-nemochonk --dump-taps, every position) token by token
        and prints the share of expert uses that find the expert in VRAM, per policy:
          static     the profile's top-N experts of each layer, never changed
          lru        N slots per layer, least recently used evicted, starting from the profile's top-N
          promote    static start; a missed expert is swapped in (evicting the least recently used slot) once it
                     has missed `--promote` times, like the engine's --promote
          oracle     the trace's own top-N per layer (the best any static profile could do on this text)
    The profile should come from other text than the trace.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from collections import OrderedDict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
from nc_taps import TapDump  # noqa: E402

MAGIC = b"NCEPROF1"


def write_eprof(path: str, counts: np.ndarray) -> None:
    nl, ne = counts.shape
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<II", nl, ne))
        f.write(counts.astype("<u8").tobytes())


def read_eprof(path: str) -> np.ndarray:
    b = pathlib.Path(path).read_bytes()
    if b[:8] != MAGIC:
        raise SystemExit(f"{path}: not an NCEPROF1 file")
    nl, ne = struct.unpack("<II", b[8:16])
    return np.frombuffer(b[16:16 + 8 * nl * ne], dtype="<u8").reshape(nl, ne)


def cmd_from_imatrix(a) -> int:
    sys.path.insert(0, str(HERE.parent.parent / "engine" / "third_party" / "strata-gguf-py"))
    from gguf import GGUFReader
    rd = GGUFReader(a.imatrix)
    rows = {}
    for t in rd.tensors:
        if t.name.endswith(".ffn_up_exps.weight.counts"):
            rows[int(t.name.split(".")[1])] = np.asarray(t.data, dtype=np.float64).reshape(-1)
    blocks = sorted(rows)
    counts = np.stack([np.rint(rows[b]) for b in blocks]).astype(np.uint64)
    write_eprof(a.out, counts)
    print(f"{a.out}: {len(blocks)} MoE layers (blocks {blocks[0]}..{blocks[-1]}), {counts.shape[1]} experts, "
          f"{int(counts.sum())} expert uses; experts never used: {int((counts == 0).sum())}")
    return 0


def simulate(trace: list[np.ndarray], prof: np.ndarray, n: int, promote: int) -> dict[str, float]:
    hits = {"static": 0, "lru": 0, "promote": 0, "oracle": 0}
    total = 0
    for li, ids in enumerate(trace):
        top = list(np.argsort(-prof[li].astype(np.float64), kind="stable")[:n])
        static = set(top)
        own = np.bincount(ids.reshape(-1), minlength=prof.shape[1])
        oracle = set(np.argsort(-own, kind="stable")[:n].tolist())
        lru = OrderedDict((e, None) for e in reversed(top))
        pro = OrderedDict((e, None) for e in reversed(top))
        miss = np.zeros(prof.shape[1], dtype=np.int64)
        for row in ids:
            for e in row.tolist():
                total += 1
                hits["static"] += e in static
                hits["oracle"] += e in oracle
                if e in lru:
                    hits["lru"] += 1
                    lru.move_to_end(e)
                else:
                    lru[e] = None
                    if len(lru) > n:
                        lru.popitem(last=False)
                if e in pro:
                    hits["promote"] += 1
                    pro.move_to_end(e)
                else:
                    miss[e] += 1
                    if promote > 0 and miss[e] >= promote:
                        miss[e] = 0
                        pro[e] = None
                        if len(pro) > n:
                            pro.popitem(last=False)
    return {k: v / total for k, v in hits.items()}


def cmd_sim(a) -> int:
    d = TapDump(a.trace)
    names = sorted((n for n in d.names() if n.endswith(".topk_ids")), key=lambda s: int(s.split(".")[1]))
    trace = [d.get(n).astype(np.int64) for n in names]
    prof = read_eprof(a.profile)
    if prof.shape[0] != len(trace):
        raise SystemExit(f"profile has {prof.shape[0]} layers, trace {len(trace)}")
    print(f"trace {a.trace}: {len(trace)} MoE layers x {len(trace[0])} tokens; profile {a.profile}")
    print(f"{'slots/layer':>11s} {'VRAM experts':>12s} {'static':>8s} {'lru':>8s} {'promote':>8s} {'oracle':>8s}")
    for n in (int(x) for x in a.slots.split(",")):
        r = simulate(trace, prof, n, a.promote)
        print(f"{n:11d} {n * len(trace):12d} {100 * r['static']:7.2f}% {100 * r['lru']:7.2f}% "
              f"{100 * r['promote']:7.2f}% {100 * r['oracle']:7.2f}%")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("from-imatrix")
    p.add_argument("imatrix")
    p.add_argument("out")
    p = sub.add_parser("sim")
    p.add_argument("--trace", required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--slots", default="64,91,116,150,200")
    p.add_argument("--promote", type=int, default=3)
    a = ap.parse_args()
    return cmd_from_imatrix(a) if a.cmd == "from-imatrix" else cmd_sim(a)


if __name__ == "__main__":
    sys.exit(main())
