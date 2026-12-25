"""Tests for tools/nc_golden.py on synthetic data: no model, no engine.

    python -m unittest tools.test_nc_golden
"""
from __future__ import annotations

import json
import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nc_golden as G  # noqa: E402
import quant_quality as QQ  # noqa: E402

V = 5000
N = 40


def make_case(d: Path):
    """A 2-segment set, a reference RUN.tsv over it, and the reference's own log-probs per position."""
    rng = random.Random(7)
    segs, rows, seginfo, lps = [], [], [], {}
    for name in ("code", "docs"):
        ids = [G.NT.BOS_ID] + [rng.randrange(10, V) for _ in range(N - 1)]
        segs.append({"name": name, "ids": ids})
        first = len(rows)
        lps[name] = []
        for p in range(N - 1):
            logits = [rng.gauss(0, 3) for _ in range(V)]
            lse = math.log(sum(math.exp(x) for x in logits))
            lp = [x - lse for x in logits]
            lps[name].append(lp)
            top = sorted(range(V), key=lambda i: -lp[i])[:G.TOPK]
            tgt = ids[p + 1]
            pairs = "\t".join(f"{i}:{lp[i]:.6f}" for i in top)
            rows.append(f"{p}\t{tgt}\t{lp[tgt]:.6f}\t{top[0]}\t{lp[top[0]]:.6f}\t{int(top[0] == tgt)}\t0\t{lp[tgt]:.6f}\t{pairs}")
        seginfo.append({"name": name, "first_line": first, "end_line": len(rows)})
    (d / "set.json").write_text(json.dumps({"version": "v1", "segments": segs}))
    (d / "ref.tsv").write_text("\n".join(rows) + "\n")
    (d / "ref.tsv.seg.json").write_text(json.dumps({"segments": seginfo}))
    return segs, lps


def write_golden(d: Path, segs, lps, teacher: Path, shift: float = 0.0):
    """What `ncx golden` writes, from the given log-probs (plus `shift` on the argmax logit, to make a difference)."""
    d.mkdir()
    for s in segs:
        name, n = s["name"], len(s["ids"])
        tb = (teacher / f"{name}.tids.bin").read_bytes()
        teach = struct.unpack_from(f"<{n * G.TOPK}i", tb, 4 + 4 * n)
        with open(d / f"{name}.bin", "wb") as fo:
            fo.write(struct.pack("<i", n))
            for q in range(n):
                lp = list(lps[name][q]) if q < n - 1 else [0.0] * V
                if q < n - 1 and shift:
                    lp[max(range(V), key=lambda i: lp[i])] += shift
                lse = math.log(sum(math.exp(x) for x in lp)) if q < n - 1 else 0.0
                top = sorted(range(V), key=lambda i: -lp[i])[:G.TOPK]
                fo.write(struct.pack("<f", lse))
                fo.write(struct.pack(f"<{G.TOPK}i", *top))
                fo.write(struct.pack(f"<{G.TOPK}f", *[lp[i] for i in top]))
                fo.write(struct.pack(f"<{G.TOPK}f", *[lp[i] for i in teach[q * G.TOPK:(q + 1) * G.TOPK]]))


class RoundTrip(unittest.TestCase):
    def test_reference_against_itself(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            segs, lps = make_case(d)
            self.assertEqual(G.main(["teacher", str(d / "ref.tsv"), str(d / "set.json"), str(d / "teacher")]), 0)
            write_golden(d / "golden", segs, lps, d / "teacher")
            self.assertEqual(G.main(["score", str(d / "golden"), str(d / "teacher"), str(d / "run.tsv")]), 0)
            res = QQ.compare(QQ.read_run(str(d / "ref.tsv")), QQ.read_run(str(d / "run.tsv")))["all"]
            self.assertEqual(res["positions"], 2 * (N - 1))
            self.assertEqual(res["top1"], 1.0)
            self.assertLess(res["kl"], 1e-6)
            self.assertLess(abs(res["ppl"] / res["ppl_ref"] - 1), 1e-6)

    def test_a_different_run_shows_up(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            segs, lps = make_case(d)
            G.main(["teacher", str(d / "ref.tsv"), str(d / "set.json"), str(d / "teacher")])
            write_golden(d / "golden", segs, lps, d / "teacher", shift=1.0)
            G.main(["score", str(d / "golden"), str(d / "teacher"), str(d / "run.tsv")])
            res = QQ.compare(QQ.read_run(str(d / "ref.tsv")), QQ.read_run(str(d / "run.tsv")))["all"]
            self.assertGreater(res["kl"], 1e-3)

    def test_other_text_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            make_case(d)
            s = json.loads((d / "set.json").read_text())
            s["segments"][0]["ids"][5] += 1
            (d / "set.json").write_text(json.dumps(s))
            with self.assertRaises(SystemExit):
                G.main(["teacher", str(d / "ref.tsv"), str(d / "set.json"), str(d / "teacher")])

    def test_a_reference_with_missing_positions_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            make_case(d)
            info = json.loads((d / "ref.tsv.seg.json").read_text())
            info["segments"][0]["end_line"] -= 5
            (d / "ref.tsv.seg.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(SystemExit, "lacks 5 of 39 positions .the first: 34"):
                G.main(["teacher", str(d / "ref.tsv"), str(d / "set.json"), str(d / "teacher")])


class EosFields(unittest.TestCase):
    def test_the_end_token_is_left_out_of_the_target(self):
        le, lt = G.eos_fields(math.log(0.3), 7, {G.NT.EOS_ID: math.log(0.4)})
        self.assertAlmostEqual(math.exp(le), 0.4)
        self.assertAlmostEqual(math.exp(lt), 0.5)      # 0.3 / (1 - 0.4)

    def test_the_end_token_as_the_target_and_an_unknown_one(self):
        self.assertEqual(G.eos_fields(-1.5, G.NT.EOS_ID, {G.NT.EOS_ID: -1.5}), (-1.5, -1.5))
        self.assertEqual(G.eos_fields(-1.5, 7, {}), (-1e30, -1.5))


if __name__ == "__main__":
    unittest.main()
