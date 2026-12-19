#!/usr/bin/env python3
"""NemoChonk expert-quant sensitivity and allocation (PLAN.md Q2/Q3, GSQ-RCO-style; not ISTA-DASLab's tools).

    python tools/nc_qsens.py sens --model OFFICIAL --taps ENGINE_DUMP --imatrix IMATRIX.gguf --ggml-lib libggml-base.so
                                   --out sens.json [--types iq2_s,iq3_xxs,iq3_s,mxfp4] [--blocks 3,4] [--threads 16]
                                   [--stream-taps DUMP]
        For every MoE block and each group (up = w1 for all 512 experts, down = w2) and each type: quantize only that
        group with ggml's quantizer (the same ggml_quantize_chunk and imatrix slice per expert that llama-quantize
        uses), run the block's routed experts on the engine's own inputs (ENGINE_DUMP: --dump-taps with
        --dump-only moe_in,topk_ids,topk_w; the streams taps may come from a shorter --stream-taps dump), and record the error of the routed output (after
        routed_expert_norm and routed_expert_up_proj) against the exact MXFP4 experts. `err` = mean squared error
        over the mean square of that block's residual streams (the scale later blocks read it at).
    python tools/nc_qsens.py alloc --sens sens.json --bpw 3.3 --out types.json [--args quant-args.sh]
        Exact knapsack: one (up, down) pair per block, total expert bits <= bpw, minimising the sum of `err`. Both
        groups have the same size (512 x 4096 x 768), so the budget is the mean bits per weight. MXFP4 pairs only with
        MXFP4 (the engine's rule). --args writes the llama-quantize --tensor-type lines (first matching pattern wins).

    python tools/nc_qsens.py gain --sens sens.json --ref REF.tsv --base BASE.tsv --group 3,4,5,7=G1.tsv ...
                                  --up q3_k --down q2_k --out gain.json
        Calibrates `err` against the output. Each G.tsv is an nc_quality.py score of a GGUF in which only that group
        of blocks has the (--up, --down) pair and every other expert is MXFP4; BASE.tsv is the same with every expert
        MXFP4. gain = (KL(G) - KL(BASE)) / sum of the group's `err` for that pair, for each of its blocks.
        `alloc --gain gain.json` then minimises the predicted KL (sum of gain x err) and prints it.

Additive error over groups is an assumption; the end-to-end check is tools/nc_quality.py.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import json
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
import nemochonk_ref as R  # noqa: E402
from nc_taps import TapDump  # noqa: E402

GGML_TYPES = {"q2_k": 10, "q3_k": 11, "q4_k": 12, "iq2_xs": 17, "iq3_xxs": 18, "iq3_s": 21, "iq2_s": 22, "iq4_xs": 23,
              "mxfp4": 39}


class TypeTraits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float_ref", ctypes.c_void_p)]


class Ggml:
    """ggml's quantize / dequantize through ctypes (ctypes drops the GIL, so threads run in parallel)."""

    def __init__(self, lib: str):
        self.lib = ctypes.CDLL(lib)
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_get_type_traits.restype = ctypes.POINTER(TypeTraits)
        self.lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
        self.to_float = {}
        self.size = {}
        for name, t in GGML_TYPES.items():
            tr = self.lib.ggml_get_type_traits(t).contents
            if tr.type_name is None or tr.type_name.decode().lower() != name:
                raise SystemExit(f"ggml type {t} is {tr.type_name!r}, expected {name}: wrong libggml")
            self.size[name] = (int(tr.blck_size), int(tr.type_size))
            self.to_float[name] = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)

    def bpw(self, name: str) -> float:
        b, s = self.size[name]
        return 8.0 * s / b

    def roundtrip(self, name: str, w: np.ndarray, imatrix: np.ndarray | None) -> np.ndarray:
        """Quantize the rows of `w` (nrows, n_per_row) to `name` and dequantize: what llama-quantize stores."""
        w = np.ascontiguousarray(w, dtype=np.float32)
        nrows, n = w.shape
        b, s = self.size[name]
        dst = np.empty(nrows * (n // b) * s, dtype=np.uint8)
        im = None if imatrix is None else np.ascontiguousarray(imatrix, dtype=np.float32)
        self.lib.ggml_quantize_chunk(GGML_TYPES[name], w.ctypes.data, dst.ctypes.data, 0, nrows, n,
                                     None if im is None else im.ctypes.data)
        out = np.empty_like(w)
        self.to_float[name](dst.ctypes.data, out.ctypes.data, w.size)
        return out


def read_imatrix(path: str) -> dict[str, np.ndarray]:
    """llama-imatrix's GGUF: per tensor `<name>.in_sum2` (n_expert x n_per_row) and `<name>.counts`; value = sum/count,
    1 where the count is 0 (tools/quantize/quantize.cpp)."""
    sys.path.insert(0, str(HERE.parent.parent / "engine" / "third_party" / "strata-gguf-py"))
    from gguf import GGUFReader
    rd = GGUFReader(path)
    sums, counts = {}, {}
    for t in rd.tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[:-8]] = np.asarray(t.data, dtype=np.float32)
        elif t.name.endswith(".counts"):
            counts[t.name[:-7]] = np.asarray(t.data, dtype=np.float32).reshape(-1)
    out = {}
    for name, s in sums.items():
        c = counts[name]
        s = s.reshape(len(c), -1)
        v = np.ones_like(s)
        nz = c > 0
        v[nz] = s[nz] / c[nz, None]
        out[name] = v
    return out


def cmd_sens(a) -> int:
    g = Ggml(a.ggml_lib)
    gtypes = {"up": (a.types_up or a.types).split(","), "down": (a.types_down or a.types).split(",")}
    types = sorted(set(gtypes["up"]) | set(gtypes["down"]))
    for t in types:
        g.lib.ggml_quantize_init(GGML_TYPES[t])
    ref = R.NemoChonkRef(a.model, R.Num("fp32", True, False), log=lambda *x: None)
    c = ref.cfg
    taps = TapDump(a.taps)
    stream_taps = TapDump(a.stream_taps or a.taps)
    imat = read_imatrix(a.imatrix)
    out_path = pathlib.Path(a.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {"types": {}, "groups": {}}
    for t in types:
        res["types"][t] = g.bpw(t)
    want = None if not a.blocks else {int(x) for x in a.blocks.split(",")}
    pool = cf.ThreadPoolExecutor(a.threads)
    torch.set_num_threads(a.threads)
    for b, blk in enumerate(c.blocks):
        if blk["ffn"] != "moe" or (want is not None and b not in want):
            continue
        if all(f"{b}.{gr}.{t}" in res["groups"] for gr in ("up", "down") for t in gtypes[gr]):
            continue
        t0 = time.time()
        p = f"layers.{blk['ffn_sub']}"
        sc = torch.from_numpy(taps.get(f"blk.{b}.moe_in").astype(np.float32))
        ids = torch.from_numpy(taps.get(f"blk.{b}.topk_ids").astype(np.int64))
        wts = torch.from_numpy(taps.get(f"blk.{b}.topk_w").astype(np.float32))
        n = min(len(sc), len(ids), len(wts))
        sc, ids, wts = sc[:n], ids[:n], wts[:n]
        st = stream_taps.get(f"blk.{b}.streams").astype(np.float64)
        stream_ms = float(np.mean(st * st))
        with torch.no_grad():
            latent = ref.linear(sc, p + ".routed_expert_down_proj")
            im_up = imat.get(f"blk.{b}.ffn_up_exps.weight")
            im_dn = imat.get(f"blk.{b}.ffn_down_exps.weight")
            if im_up is None or im_dn is None:
                raise SystemExit(f"block {b}: no imatrix for ffn_up_exps / ffn_down_exps")
            acc = torch.zeros(n, c.latent)
            accq = {(gr, t): torch.zeros(n, c.latent) for gr in ("up", "down") for t in gtypes[gr]}

            def load(e):
                w1 = R.dequant_mxfp4(ref.st.u8(f"{p}.experts.{e}.w1.weight"), ref.st.u8(f"{p}.experts.{e}.w1.weight_scale"))
                w2 = R.dequant_mxfp4(ref.st.u8(f"{p}.experts.{e}.w2.weight"), ref.st.u8(f"{p}.experts.{e}.w2.weight_scale"))
                w1n, w2n = w1.numpy(), w2.numpy()
                q = {}
                for t in gtypes["up"]:
                    q["up", t] = torch.from_numpy(g.roundtrip(t, w1n, im_up[e]))
                for t in gtypes["down"]:
                    q["down", t] = torch.from_numpy(g.roundtrip(t, w2n, im_dn[e]))
                return e, w1, w2, q

            experts = sorted(torch.unique(ids).tolist())
            batch = 2 * a.threads                          # bounded: one expert's round trips are about 100 MB

            def done():
                for i in range(0, len(experts), batch):
                    yield from pool.map(load, experts[i:i + batch])

            for e, w1, w2, q in done():
                rows, slot = (ids == e).nonzero(as_tuple=True)
                x = latent[rows]
                wt = wts[rows, slot, None]
                h = ref.relu2(x @ w1.T, routed=True)
                acc.index_add_(0, rows, (h @ w2.T) * wt)
                for t in gtypes["up"]:
                    hq = ref.relu2(x @ q["up", t].T, routed=True)
                    accq["up", t].index_add_(0, rows, (hq @ w2.T) * wt)
                for t in gtypes["down"]:
                    accq["down", t].index_add_(0, rows, (h @ q["down", t].T) * wt)

            def routed(v):
                return ref.linear(R.rms(v, ref.w(p + ".routed_expert_norm.weight"), c.eps), p + ".routed_expert_up_proj")

            r0 = routed(acc)
            r0_ms = float((r0.double() ** 2).mean())
            for (gr, t), v in accq.items():
                d = (routed(v) - r0).double()
                mse = float((d ** 2).mean())
                res["groups"][f"{b}.{gr}.{t}"] = {"block": b, "group": gr, "type": t, "mse": mse,
                                                  "rel": mse / r0_ms, "err": mse / stream_ms}
        out_path.write_text(json.dumps(res, indent=1))
        msg = " ".join(f"{gr}/{t}={res['groups'][f'{b}.{gr}.{t}']['err']:.3e}" for gr in ("up", "down") for t in gtypes[gr])
        print(f"block {b}: {n} tokens, {len(experts)} experts, {time.time() - t0:.0f}s  {msg}", flush=True)
    return 0


def cmd_alloc(a) -> int:
    """One (up, down) pair per MoE block. strata-nemochonk takes a block's experts either both MXFP4 or both K/i-quants
    (nc_engine.cu: "unsupported GGUF expert quant pair"), so MXFP4 is only ever paired with MXFP4."""
    s = json.loads(pathlib.Path(a.sens).read_text())
    bpw = s["types"]
    allowed = set(a.types.split(",")) if a.types else set(bpw)
    blocks = sorted({v["block"] for v in s["groups"].values()})

    def measured(b, gr):
        return [t for t in sorted(bpw) if t in allowed and f"{b}.{gr}.{t}" in s["groups"]]

    unit = {t: round(bpw[t] * 256 / 8) for t in bpw}          # bytes per 256 weights
    gain = {int(k): v for k, v in json.loads(pathlib.Path(a.gain).read_text())["gain"].items()} if a.gain else {}
    if gain and set(gain) != set(blocks):
        raise SystemExit(f"--gain covers blocks {sorted(gain)}, sens has {blocks}")
    opts = {}
    for b in blocks:
        ups, downs = measured(b, "up"), measured(b, "down")
        pairs = [(u, d) for u in ups for d in downs if (u == "mxfp4") == (d == "mxfp4")]
        if not pairs:
            raise SystemExit(f"block {b}: no usable (up, down) pair measured")
        g = gain.get(b, 1.0)
        opts[b] = [(u, d, g * (s["groups"][f"{b}.up.{u}"]["err"] + s["groups"][f"{b}.down.{d}"]["err"]),
                    unit[u] + unit[d]) for u, d in pairs]
    cap = int(a.bpw * 256 / 8 * 2 * len(blocks) + 1e-9)
    INF = float("inf")
    best = [0.0] + [INF] * cap
    choice: list[list[int]] = []
    for b in blocks:
        nb = [INF] * (cap + 1)
        ch = [-1] * (cap + 1)
        for k, (_, _, e, w) in enumerate(opts[b]):
            for used in range(cap - w + 1):
                if best[used] < INF and best[used] + e < nb[used + w]:
                    nb[used + w] = best[used] + e
                    ch[used + w] = k
        best = nb
        choice.append(ch)
    end = min(range(cap + 1), key=lambda i: best[i])
    if best[end] == INF:
        raise SystemExit("budget too small for the cheapest pair")
    pick = {}
    used = end
    for bi in range(len(blocks) - 1, -1, -1):
        u, d, _, w = opts[blocks[bi]][choice[bi][used]]
        pick[blocks[bi]] = (u, d)
        used -= w
    mean_bpw = sum(bpw[u] + bpw[d] for u, d in pick.values()) / (2 * len(blocks))
    out = {"bpw_budget": a.bpw, "bpw": mean_bpw, "err_sum": best[end],
           "types": {f"{b}.up": pick[b][0] for b in blocks} | {f"{b}.down": pick[b][1] for b in blocks}}
    for b in blocks:
        print(f"block {b:2d}: up {pick[b][0]:8s} down {pick[b][1]}")
    what = "predicted KL over MXFP4 experts" if gain else "sum err"
    print(f"mean {mean_bpw:.4f} bpw (budget {a.bpw}), {what} {best[end]:.4e}")
    for u, d in sorted({(u, d) for b in blocks for u, d, _, _ in opts[b]}):   # one pair everywhere, for comparison
        if all(any((x, y) == (u, d) for x, y, _, _ in opts[b]) for b in blocks):
            e = sum(next(v for x, y, v, _ in opts[b] if (x, y) == (u, d)) for b in blocks)
            print(f"  everywhere {u}/{d}: {(bpw[u] + bpw[d]) / 2:.4f} bpw, {what} {e:.4e}")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    if a.args:
        lines = []
        for b in blocks:
            lines.append(f"--tensor-type 'blk\\.{b}\\.ffn_up_exps={pick[b][0]}'")
            lines.append(f"--tensor-type 'blk\\.{b}\\.ffn_down_exps={pick[b][1]}'")
        pathlib.Path(a.args).write_text("# nc_qsens.py alloc: expert types per block (put before DENSE_ARGS)\n"
                                        "NC_EXPERT_ARGS=(\n  " + "\n  ".join(lines) + "\n)\n")
    return 0


def cmd_gain(a) -> int:
    import quant_quality as QQ
    s = json.loads(pathlib.Path(a.sens).read_text())["groups"]
    ref = QQ.read_run(a.ref)
    kl0 = QQ.compare(ref, QQ.read_run(a.base))["all"]["kl"]
    out = {"ref": a.ref, "base": a.base, "base_kl": kl0, "pair": [a.up, a.down], "gain": {}, "groups": []}
    print(f"base (all MXFP4) KL {kl0:.5f}")
    for spec in a.group:
        blks, tsv = spec.split("=", 1)
        bl = [int(x) for x in blks.split(",")]
        kl = QQ.compare(ref, QQ.read_run(tsv))["all"]["kl"]
        err = sum(s[f"{b}.up.{a.up}"]["err"] + s[f"{b}.down.{a.down}"]["err"] for b in bl)
        g = (kl - kl0) / err
        for b in bl:
            out["gain"][str(b)] = g
        out["groups"].append({"blocks": bl, "tsv": tsv, "kl": kl, "err": err, "gain": g})
        print(f"blocks {blks:14s} KL {kl:.5f}  dKL {kl - kl0:.5f}  sum err {err:.4e}  gain {g:.4e}")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


def cmd_predict(a) -> int:
    s = json.loads(pathlib.Path(a.sens).read_text())["groups"]
    gain = {int(k): v for k, v in json.loads(pathlib.Path(a.gain).read_text())["gain"].items()}
    for path in a.types:
        t = json.loads(pathlib.Path(path).read_text())["types"]
        kl = sum(g * (s[f"{b}.up.{t[f'{b}.up']}"]["err"] + s[f"{b}.down.{t[f'{b}.down']}"]["err"]) for b, g in gain.items())
        print(f"{path}: predicted KL over MXFP4 experts {kl:.5f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sens")
    p.add_argument("--model", required=True)
    p.add_argument("--taps", required=True)
    p.add_argument("--stream-taps", help="a dump with the streams taps (default --taps; a short prompt is enough)")
    p.add_argument("--imatrix", required=True)
    p.add_argument("--ggml-lib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--types", default="iq2_s,iq3_xxs,iq3_s,mxfp4", help="types for both groups")
    p.add_argument("--types-up", default="", help="types for ffn_up_exps (default --types)")
    p.add_argument("--types-down", default="", help="types for ffn_down_exps (default --types)")
    p.add_argument("--blocks", default="")
    p.add_argument("--threads", type=int, default=16)
    p = sub.add_parser("alloc")
    p.add_argument("--sens", required=True)
    p.add_argument("--bpw", type=float, default=3.3)
    p.add_argument("--types", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--args")
    p.add_argument("--gain", help="gain.json from the gain command: minimise predicted KL instead of sum err")
    p = sub.add_parser("gain")
    p.add_argument("--sens", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--group", action="append", required=True, help="B,B,B=SCORE.tsv")
    p.add_argument("--up", default="q3_k")
    p.add_argument("--down", default="q2_k")
    p.add_argument("--out", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--sens", required=True)
    p.add_argument("--gain", required=True)
    p.add_argument("types", nargs="+", help="types.json files (alloc --out)")
    a = ap.parse_args()
    return {"sens": cmd_sens, "alloc": cmd_alloc, "gain": cmd_gain, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
