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

With --floor FLOOR_DIR (the serve-mode reference, `nemochonk_ref.py --rounding serve`: the same math with Mistral's
BF16 rounding), the real-model gates of CLAUDE.md rule 3 are used instead. They measure the engine against the BF16
noise floor, i.e. how far Mistral's own BF16 path is from the fp32 reference (decided 2026-12-18):

* float taps: rel <= max(--rel, F * rel_floor) and 1 - cos <= max(1 - --cos, F^2 * (1 - cos_floor)), F = --floor-factor
* topk_ids: a row may differ when it is a near-tie (--tie), when the floor's set also differs on that row, or when
  the measured router-key error explains it: for the experts swapped in or out, key_ref[a] - key_ref[b] <=
  err[a] + err[b], with err = |sigmoid(router_logits_test) - sigmoid(router_logits_ref)| (the bias cancels)
* routed_out / ffn_out skip the tokens whose expert set differs in the test or in the floor
* a reference run with --force-routing TEST (meta forced_routing) computed with the test's expert sets: then no
  token is skipped, and its topk_ids (its own selection) are still checked with the rules above
* logits: KL <= max(--kl, 2 * KL_floor); the same argmax unless the reference's top-2 gap is within 2 * max_abs
* greedy: the first difference must come at a step whose top-2 logit gap in the reference (greedy_gap) is <=
  max(0.1, 2 * the last-position max_abs logit error); later tokens then follow different text and are not compared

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


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def row_sets(d: TapDump | None, name: str) -> dict[int, set]:
    if d is None or name not in d.taps:
        return {}
    v = d.get(name)
    return {p: set(v[i].tolist()) for i, p in enumerate(d.rows(name))}


def compare_one(ref: TapDump, test: TapDump, a, floor: TapDump | None = None) -> tuple[bool, list[str]]:
    F = getattr(a, "floor_factor", 1.5)
    lines = []
    first_fail = None
    ok_all = True
    names = set(ref.taps) | {n for n in test.taps}
    names |= {f"{m.group(1)}.ffn_out" for n in ref.taps if (m := re.match(r"(blk\.\d+)\.routed_out$", n))}
    names.discard("tokens")
    names = {n for n in names if not n.endswith(".router_keys") and n != "greedy_gap"}
    if "tokens" in ref.taps and "tokens" in test.taps:
        if not np.array_equal(ref.get("tokens"), test.get("tokens")):
            return False, ["prompt tokens differ between the dumps: not the same input"]
    hdr = f"{'tap':28s} {'rows':>5s} {'cos':>10s} {'rel_l2':>10s} {'max_abs':>10s}  result"
    if floor is not None:
        hdr += "  (floor rel_l2 / gate)"
    lines.append(hdr)
    last_logit_err = None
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
            if not ok and floor is not None and "greedy_gap" in ref.taps:
                gaps = dict(zip(ref.rows("greedy_gap"), ref.get("greedy_gap").tolist()))
                gap = gaps.get(rows[int(diff[0])])
                tau = max(0.1, 2.0 * (last_logit_err or 0.0))
                if gap is not None and gap <= tau:
                    ok = True
                    status += f": near-tie (ref top-2 gap {gap:.3f} <= {tau:.3f}), allowed"
                elif gap is not None:
                    status += f": ref top-2 gap {gap:.3f} > {tau:.3f}"
            lines.append(f"{name:28s} {len(rows):5d} {'':>10s} {'':>10s} {'':>10s}  {status}")
        elif name.endswith(".topk_ids"):
            keys_name = name.replace(".topk_ids", ".router_keys")
            keys = ref.get(keys_name) if keys_name in ref.taps else None
            k = rv.shape[1]
            bad, ties, explained = [], [], []
            fsets = row_sets(floor, name)
            ln = name.replace(".topk_ids", ".router_logits")
            lr = dict(zip(ref.rows(ln), ref.get(ln))) if ln in ref.taps else {}
            lt = dict(zip(test.rows(ln), test.get(ln))) if ln in test.taps else {}
            for j, (x, y) in enumerate(zip(rv[ri], tv[ti])):
                sx, sy = set(x.tolist()), set(y.tolist())
                if sx == sy:
                    continue
                gap = None
                krow = None
                if keys is not None:
                    krow = keys[ref.rows(keys_name).index(rows[j])]
                    srt = np.sort(krow)[::-1]
                    gap = float(srt[k - 1] - srt[k]) if srt.size > k else None
                if gap is not None and gap <= a.tie:
                    ties.append((rows[j], gap))
                    continue
                if floor is not None:
                    if rows[j] in fsets and fsets[rows[j]] != sx:
                        explained.append((rows[j], gap))
                        continue
                    p = rows[j]
                    if krow is not None and p in lr and p in lt:
                        err = np.abs(sigmoid(lt[p]) - sigmoid(lr[p]))
                        if all(krow[e_out] - krow[e_in] <= err[e_out] + err[e_in] for e_out in sx - sy for e_in in sy - sx):
                            explained.append((rows[j], gap))
                            continue
                bad.append((rows[j], gap))
            ok = not bad
            notes = []
            if ties:
                notes.append(f"{len(ties)} near-tie row(s)")
            if explained:
                notes.append(f"{len(explained)} row(s) within the floor / router-key error")
            status = ("same sets" if not notes else ", ".join(notes)) if not bad else (
                f"FAIL {len(bad)} row(s) differ, first pos {bad[0][0]}"
                + (f" (gap {bad[0][1]:.2e})" if bad[0][1] is not None else "") + ("; " + ", ".join(notes) if notes else ""))
            lines.append(f"{name:28s} {len(rows):5d} {'':>10s} {'':>10s} {'':>10s}  {status}")
        elif name.endswith(".topk_w"):
            idn = name.replace(".topk_w", ".topk_ids")
            ids_t = get(test, idn)
            tr2 = rows_of(test, idn)

            def weights(d, vals, vrows):
                """{pos: {expert: weight}} of dump d. A forced-routing reference computed its weights for the test's
                expert ids, in the test's order (its own topk_ids tap is its unforced choice)."""
                if d is None or vals is None:
                    return {}
                forced_d = bool(d.meta.get("forced_routing"))
                ids_d, rows_d = (ids_t, tr2) if forced_d else (get(d, idn), rows_of(d, idn))
                if ids_d is None:
                    return {}
                return {p: dict(zip(ids_d[rows_d.index(p)].tolist(), vals[vrows.index(p)].tolist()))
                        for p in rows if p in rows_d and p in vrows}

            wr_all = weights(ref, rv, rr)
            fv = get(floor, name) if floor is not None else None
            wf_all = weights(floor, fv, rows_of(floor, name) if fv is not None else [])
            pa, pb, pf = [], [], []
            for p in rows:
                xt = ids_t[tr2.index(p)]
                wr = wr_all.get(p, {})
                if set(wr) != set(xt.tolist()):
                    continue
                wt = dict(zip(xt.tolist(), tv[tr.index(p)].tolist()))
                wf = wf_all.get(p)
                for e in wr:
                    pa.append(wr[e])
                    pb.append(wt[e])
                    if wf is not None and pf is not None and e in wf:
                        pf.append(wf[e])
                    else:
                        pf = None
            cos, rel, mx = float_stats(np.array(pa), np.array(pb)) if pa else (1.0, 0.0, 0.0)
            cos_gate, rel_gate, floor_note = a.cos, a.rel, ""
            if pf and len(pf) == len(pa):
                fcos, frel, _ = float_stats(np.array(pa), np.array(pf))
                rel_gate = max(a.rel, F * frel)
                cos_gate = min(a.cos, 1.0 - F * F * (1.0 - fcos))
                floor_note = f"  ({frel:.2e} / {rel_gate:.2e})"
            ok = cos >= cos_gate and rel <= rel_gate
            lines.append(f"{name:28s} {len(rows):5d} {cos:10.7f} {rel:10.2e} {mx:10.2e}  {'ok' if ok else 'FAIL'}{floor_note}")
        else:
            skipped = 0
            kept_rows = list(rows)
            m = re.match(r"(blk\.\d+)\.(routed_out|ffn_out)$", name)
            idn = f"{m.group(1)}.topk_ids" if m else None
            forced = bool(ref.meta.get("forced_routing"))     # the reference used the test's expert sets
            if idn and idn in ref.taps and idn in test.taps and not forced:
                ids_r, ids_t = ref.get(idn), test.get(idn)
                rr2, tr2 = ref.rows(idn), test.rows(idn)
                fsets = row_sets(floor, idn)
                keep = [j for j, p in enumerate(rows)
                        if p not in rr2 or p not in tr2
                        or (set(ids_r[rr2.index(p)].tolist()) == set(ids_t[tr2.index(p)].tolist())
                            and fsets.get(p, set(ids_r[rr2.index(p)].tolist())) == set(ids_r[rr2.index(p)].tolist()))]
                skipped = len(rows) - len(keep)
                kept_rows = [rows[j] for j in keep]
                ri = [ri[j] for j in keep]
                ti = [ti[j] for j in keep]
            rsel, tsel = rv[ri], tv[ti]
            if rsel.shape != tsel.shape:
                lines.append(f"{name:28s} {len(rows):5d}  shape {rsel.shape} vs {tsel.shape}  FAIL")
                ok = False
            else:
                cos, rel, mx = float_stats(rsel, tsel)
                cos_gate, rel_gate = a.cos, a.rel
                fv = get(floor, name) if floor is not None else None
                floor_note = ""
                if fv is not None:
                    fr = rows_of(floor, name)
                    if kept_rows and all(p in fr for p in kept_rows):
                        fsel = fv[[fr.index(p) for p in kept_rows]]
                        if rsel.shape == fsel.shape:
                            fcos, frel, _ = float_stats(rsel, fsel)
                            rel_gate = max(a.rel, F * frel)
                            cos_gate = min(a.cos, 1.0 - F * F * (1.0 - fcos))
                            floor_note = f"  ({frel:.2e} / {rel_gate:.2e})"
                ok = cos >= cos_gate and rel <= rel_gate
                extra = ""
                if name == "logits":
                    kl = kl_last(rsel[-1], tsel[-1])
                    last_logit_err = float(np.abs(rsel[-1].astype(np.float64) - tsel[-1]).max())
                    same = int(rsel[-1].argmax()) == int(tsel[-1].argmax())
                    kl_gate = a.kl
                    if floor is not None and fv is not None:
                        kl_gate = max(a.kl, 2.0 * kl_last(rsel[-1], fv[-1]))
                        if not same:
                            top2 = np.sort(rsel[-1])[-2:]
                            same = float(top2[1] - top2[0]) <= 2.0 * last_logit_err
                    ok = ok and kl <= kl_gate and same
                    extra = f" KL={kl:.2e}" + (f" (gate {kl_gate:.2e})" if floor is not None else "") + \
                            f" argmax {'same' if same else 'DIFFERS'}"
                if skipped:
                    extra += f" ({skipped} token(s) with other experts skipped)"
                lines.append(f"{name:28s} {len(ri):5d} {cos:10.7f} {rel:10.2e} {mx:10.2e}  {'ok' if ok else 'FAIL'}{extra}{floor_note}")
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
    ap.add_argument("--floor", help="serve-mode reference dump: gate relative to the BF16 noise floor (CLAUDE.md rule 3)")
    ap.add_argument("--floor-factor", type=float, default=1.5)
    a = ap.parse_args(argv)
    fd = dumps_in(pathlib.Path(a.floor)) if a.floor else {}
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
        fl = fd.get(name) if a.floor else None
        if a.floor and fl is None:
            print(f"no floor dump for {name or r.name}", file=sys.stderr)
            return 2
        ok, lines = compare_one(TapDump(r), TapDump(t), a, TapDump(fl) if fl else None)
        all_ok &= ok
        print(f"== {name or r.name}: {r}  vs  {t}")
        print("\n".join(lines))
        print()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
