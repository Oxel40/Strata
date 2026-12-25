"""Tests for engine/tests/nemochonk/nemochonk_fp32_ref.py on hand-worked values: no model, no engine.  Needs torch.

    python -m unittest tools.test_nemochonk_fp32_ref
"""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("torch is not installed") from None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT.parent / "engine" / "tests" / "nemochonk"))
import nemochonk_fp32_ref as R  # noqa: E402
import quant_quality as QQ  # noqa: E402


class Weights(unittest.TestCase):
    def test_mxfp4_low_nibble_is_the_even_column_and_each_32_have_a_scale(self):
        w = torch.zeros(1, 32, dtype=torch.uint8)
        w[0, 0] = 0x72                                  # columns 0, 1: codes 2 and 7
        w[0, 16] = 0x9F                                 # columns 32, 33: codes 15 and 9
        x = R.dequant_mxfp4(w, torch.tensor([[127, 128]], dtype=torch.uint8))   # scales 1 and 2
        self.assertEqual(x.shape, (1, 64))
        self.assertEqual(x[0, :2].tolist(), [1.0, 6.0])
        self.assertEqual(x[0, 32:34].tolist(), [-12.0, -1.0])
        self.assertEqual(int(x.count_nonzero()), 4)

    def test_e4m3_rounds_to_even_and_clamps_in_units_of_the_block_scale(self):
        w = torch.zeros(1, 64)
        w[0, :3] = torch.tensor([1.0625, 1.1875, 1000.0])          # two ties, one too large
        w[0, 32:35] = torch.tensor([2.125, 2.375, 1000.0])         # twice the ties, at scale 2
        x = R.e4m3_roundtrip(w, torch.tensor([[1.0, 2.0]]))
        self.assertEqual(x[0, :3].tolist(), [1.0, 1.25, 448.0])
        self.assertEqual(x[0, 32:35].tolist(), [2.0, 2.5, 896.0])


class Pattern(unittest.TestCase):
    def test_blocks_and_the_index_each_ffn_is_stored_under(self):
        b = [(x["mixer"], x["mixer_sub"], x["ffn"], x["ffn_sub"]) for x in R.parse_pattern("M-*EM")]
        self.assertEqual(b, [("gdp", 0, "dense", 1),    # a dense FFN has its own index
                             ("dsa", 2, "moe", 2),      # a MoE is stored under its mixer's
                             ("gdp", 4, None, None)])

    def test_a_pattern_it_does_not_know_is_refused(self):
        for bad in ("-M", "M-E", "MX"):
            with self.assertRaises(ValueError):
                R.parse_pattern(bad)


class ScoreRows(unittest.TestCase):
    def test_quant_quality_reads_the_rows_back(self):
        logits = torch.randn(4, 200, generator=torch.Generator().manual_seed(1)) * 3
        logits[1, R.EOS] = logits[1].max() + 1          # </s> is likely at position 1
        ids, lp = [1, 50, 60, R.EOS], torch.log_softmax(logits.double(), -1)
        f = io.StringIO()
        self.assertEqual(R.score_rows(logits, ids, f), 3)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ref.tsv"
            p.write_text(f.getvalue())
            Path(f"{p}.seg.json").write_text(json.dumps({"segments": [{"name": "s", "first_line": 0, "end_line": 3}]}))
            rows = QQ.read_run(str(p))["s"]
        for q in range(3):
            tgt, lt, am, top = rows[q]
            self.assertEqual((tgt, am), (ids[q + 1], int(lp[q].argmax())))
            self.assertAlmostEqual(lt, float(lp[q, tgt]), places=5)
            self.assertEqual([i for i, _ in top], torch.topk(lp[q], 64).indices.tolist())
        fields = [line.split("\t") for line in f.getvalue().splitlines()]
        p_eos = math.exp(float(lp[1, R.EOS]))
        self.assertAlmostEqual(float(fields[1][6]), math.log(p_eos), places=5)
        self.assertAlmostEqual(float(fields[1][7]), float(lp[1, 60]) - math.log(1 - p_eos), places=5)
        self.assertEqual(fields[2][6], fields[2][7])    # the target is </s> itself


if __name__ == "__main__":
    unittest.main()
