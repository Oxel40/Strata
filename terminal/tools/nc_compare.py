#!/usr/bin/env python3
"""tools/nc_compare.py - compare two NemoChonk tap dumps (nc-taps-1) tap by tap and name the first failing layer.

    python terminal/tools/nc_compare.py REF_DIR TEST_DIR [--cos 0.9999] [--rel 1e-2] [--tie 1e-4] [--kl 1e-4]

REF_DIR is normally the fp32 reference (terminal/ref/nemochonk_ref.py --out), TEST_DIR the engine
(strata-nemochonk --dump-taps). Both may hold one dump or one subfolder per prompt. One table row per tap, in
forward order; the first failing tap is the one to fix (later layers inherit its error). Gates, from CLAUDE.md:

* float taps: cosine >= --cos and relative L2 (||test - ref|| / ||ref||) <= --rel, over the rows both dumps hold
* topk_ids: identical sets per token, except rows where the reference's 10th and 11th selection scores
  (router_keys) are within --tie: those are listed as near-ties, not failures
* topk_w: compared per expert on the rows whose sets agree; routed_out and ffn_out of a MoE block likewise skip
  the tokens whose expert sets differ (counted in the result), since a different expert changes them by design
* logits (last row): KL(ref || test) <= --kl, and the same argmax
* greedy: identical tokens; the first difference is reported

Exit code 0 when every gate passes, 1 when one fails, 2 on bad input.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ref"))
from nc_taps import TapDump  # noqa: E402

_BLOCK_ORDER = ["moe_in", "router_logits", "topk_ids", "topk_w", "attn_in", "mixer_out", "mixer_streams",
                "ffn_in", "shared_out", "routed_out", "ffn_out", "streams"]


def tap_order(names: set[str]) -> list[str]:
    def key(n: str):
        if n == "embd":
            return (0, 0, 0)
        m = re.match(r"blk\.(\d+)\.(.+)$", n)
        if m:
            sub = m.group(2)
            return (1, int(m.group(1)), _BLOCK_ORDER.index(sub) if sub in _BLOCK_ORDER else 99)
        return (2, {"final_h": 0, "logits": 1, "greedy": 2}.get(n, 9), 0)
    return sorted(names, key=key)


def common_rows(ref: TapDump, test: TapDump, name: str):
    rr, tr = ref.rows(name), test.rows(name)
    rows = sorted(set(rr) & set(tr))
    ri = {p: i for i, p in enumerate(rr)}
    ti = {p: i for i, p in enumerate(tr)}
    return rows, [ri[p] for p in rows], [ti[p] for p in rows]


def get(d: TapDump, name: str) -> np.ndarray | None:
    if name in d.taps:
        return d.get(name)
    m = re.match(r"(blk\.\d+)\.ffn_out$", name)
    if m and f"{m.group(1)}.routed_out" in d.taps and f"{m.group(1)}.shared_out" in d.taps:
        return d.get(f"{m.group(1)}.routed_out") + d.get(f"{m.group(1)}.shared_out")
    return None


def rows_of(d: TapDump, name: str) -> list[int]:
    if name in d.taps:
        return d.rows(name)
    m = re.match(r"(blk\.\d+)\.ffn_out$", name)
    return d.rows(f"{m.group(1)}.routed_out")


def float_stats(a: np.ndarray, b: np.ndarray):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(a @ b / (na * nb)) if na > 0 and nb > 0 else (1.0 if na == nb else 0.0)
    rel = float(np.linalg.norm(b - a) / na) if na > 0 else float(np.linalg.norm(b))
    return cos, rel, float(np.abs(b - a).max()) if a.size else 0.0


def kl_last(ref_logits: np.ndarray, test_logits: np.ndarray) -> float:
    p = ref_logits.astype(np.float64) - ref_logits.max()
    q = test_logits.astype(np.float64) - test_logits.max()
    lp = p - np.log(np.exp(p).sum())
    lq = q - np.log(np.exp(q).sum())
    return float((np.exp(lp) * (lp - lq)).sum())


def compare_one(ref: TapDump, test: TapDump, a) -> tuple[bool, list[str]]:
    lines = []
    first_fail = None
    ok_all = True
    names = set(ref.taps) | {n for n in test.taps}
    names |= {f"{m.group(1)}.ffn_out" for n in ref.taps if (m := re.match(r"(blk\.\d+)\.routed_out$", n))}
    names.discard("tokens")
    names = {n for n in names if not n.endswith(".router_keys")}
    if "tokens" in ref.taps and "tokens" in test.taps:
        if not np.array_equal(ref.get("tokens"), test.get("tokens")):
            return False, ["prompt tokens differ between the dumps: not the same input"]
    hdr = f"{'tap':28s} {'rows':>5s} {'cos':>10s} {'rel_l2':>10s} {'max_abs':>10s}  result"
    lines.append(hdr)
    for name in tap_order(names):
        rv, tv = get(ref, name), get(test, name)
        if rv is None or tv is None:
            lines.append(f"{name:28s} {'-':>5s} {'':>10s} {'':>10s} {'':>10s}  only in {'test' if rv is None else 'ref'}")
            continue
        rr, tr = rows_of(ref, name), rows_of(test, name)
        rows = sorted(set(rr) & set(tr))
        ri = [rr.index(p) for p in rows]
        ti = [tr.index(p) for p in rows]
        status, ok = "", True
        if name == "greedy":
            g1, g2 = rv[ri], tv[ti]
            diff = np.nonzero(g1 != g2)[0]
            ok = diff.size == 0
            status = "same" if ok else f"DIFFER at token {int(diff[0])} (ref {int(g1[diff[0]])}, test {int(g2[diff[0]])})"
            lines.append(f"{name:28s} {len(rows):5d} {'':>10s} {'':>10s} {'':>10s}  {status}")
        elif name.endswith(".topk_ids"):
            keys_name = name.replace(".topk_ids", ".router_keys")
            keys = ref.get(keys_name) if keys_name in ref.taps else None
            k = rv.shape[1]
            bad, ties = [], []
            for j, (x, y) in enumerate(zip(rv[ri], tv[ti])):
                if set(x.tolist()) == set(y.tolist()):
                    continue
                gap = None
                if keys is not None:
                    srt = np.sort(keys[ref.rows(keys_name).index(rows[j])])[::-1]
                    gap = float(srt[k - 1] - srt[k]) if srt.size > k else None
                (ties if gap is not None and gap <= a.tie else bad).append((rows[j], gap))
            ok = not bad
            status = "same sets" if not bad and not ties else (
                f"{len(ties)} near-tie row(s)" if not bad else f"FAIL {len(bad)} row(s) differ, first pos {bad[0][0]}"
                + (f" (gap {bad[0][1]:.2e})" if bad[0][1] is not None else ""))
            lines.append(f"{name:28s} {len(rows):5d} {'':>10s} {'':>10s} {'':>10s}  {status}")
        elif name.endswith(".topk_w"):
            idn = name.replace(".topk_w", ".topk_ids")
            ids_r, ids_t = get(ref, idn), get(test, idn)
            rr2, tr2 = rows_of(ref, idn), rows_of(test, idn)
            pa, pb = [], []
            for p in rows:
                xr, xt = ids_r[rr2.index(p)], ids_t[tr2.index(p)]
                if set(xr.tolist()) != set(xt.tolist()):
                    continue
                wr = dict(zip(xr.tolist(), rv[rr.index(p)].tolist()))
                wt = dict(zip(xt.tolist(), tv[tr.index(p)].tolist()))
                for e in wr:
                    pa.append(wr[e])
                    pb.append(wt[e])
            cos, rel, mx = float_stats(np.array(pa), np.array(pb)) if pa else (1.0, 0.0, 0.0)
            ok = cos >= a.cos and rel <= a.rel
            lines.append(f"{name:28s} {len(rows):5d} {cos:10.7f} {rel:10.2e} {mx:10.2e}  {'ok' if ok else 'FAIL'}")
        else:
            skipped = 0
            m = re.match(r"(blk\.\d+)\.(routed_out|ffn_out)$", name)
            idn = f"{m.group(1)}.topk_ids" if m else None
            if idn and idn in ref.taps and idn in test.taps:
                ids_r, ids_t = ref.get(idn), test.get(idn)
                rr2, tr2 = ref.rows(idn), test.rows(idn)
                keep = [j for j, p in enumerate(rows)
                        if p not in rr2 or p not in tr2
                        or set(ids_r[rr2.index(p)].tolist()) == set(ids_t[tr2.index(p)].tolist())]
                skipped = len(rows) - len(keep)
                ri = [ri[j] for j in keep]
                ti = [ti[j] for j in keep]
            rsel, tsel = rv[ri], tv[ti]
            if rsel.shape != tsel.shape:
                lines.append(f"{name:28s} {len(rows):5d}  shape {rsel.shape} vs {tsel.shape}  FAIL")
                ok = False
            else:
                cos, rel, mx = float_stats(rsel, tsel)
                ok = cos >= a.cos and rel <= a.rel
                extra = ""
                if name == "logits":
                    kl = kl_last(rsel[-1], tsel[-1])
                    same = int(rsel[-1].argmax()) == int(tsel[-1].argmax())
                    ok = ok and kl <= a.kl and same
                    extra = f" KL={kl:.2e} argmax {'same' if same else 'DIFFERS'}"
                if skipped:
                    extra += f" ({skipped} token(s) with other experts skipped)"
                lines.append(f"{name:28s} {len(ri):5d} {cos:10.7f} {rel:10.2e} {mx:10.2e}  {'ok' if ok else 'FAIL'}{extra}")
        if not ok:
            ok_all = False
            if first_fail is None:
                first_fail = name
    lines.append("")
    lines.append(f"FIRST FAILING TAP: {first_fail}" if first_fail else "ALL GATES PASS")
    return ok_all, lines


def dumps_in(path: pathlib.Path) -> dict[str, pathlib.Path]:
    if (path / "manifest.json").exists():
        return {"": path}
    return {p.name: p for p in sorted(path.iterdir()) if (p / "manifest.json").exists()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--cos", type=float, default=0.9999)
    ap.add_argument("--rel", type=float, default=1e-2)
    ap.add_argument("--tie", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=1e-4)
    a = ap.parse_args(argv)
    rd, td = dumps_in(pathlib.Path(a.ref)), dumps_in(pathlib.Path(a.test))
    if not rd or not td:
        print("no nc-taps-1 dump found", file=sys.stderr)
        return 2
    pairs = [("", rd[""], td[""])] if "" in rd and "" in td else [(k, rd[k], td[k]) for k in rd if k in td]
    if not pairs:
        print("the two folders have no prompt in common", file=sys.stderr)
        return 2
    all_ok = True
    for name, r, t in pairs:
        ok, lines = compare_one(TapDump(r), TapDump(t), a)
        all_ok &= ok
        print(f"== {name or r.name}: {r}  vs  {t}")
        print("\n".join(lines))
        print()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
