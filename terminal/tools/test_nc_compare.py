"""Tests for tools/nc_compare.py and ref/nc_taps.py: the NemoChonk parity gates on synthetic tap dumps (no GPU, no model)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ref"))

import nc_compare  # noqa: E402
from nc_taps import TapDump, TapWriter  # noqa: E402


def make_dump(path: pathlib.Path, *, noise: float = 0.0, flip_row: int | None = None, keys_gap: float = 1.0,
              rows: list[int] | None = None, seed: int = 0) -> None:
    """A 2-block dump: 6 tokens, dim 64, 16 experts, top-4. `flip_row` swaps the 4th expert for the 5th there."""
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(42)
    T, D, E, K = 6, 64, 16, 4
    tw = TapWriter(path, rows=rows)

    def f(shape):
        x = base.standard_normal(shape).astype(np.float32)
        return x + noise * rng.standard_normal(shape).astype(np.float32)

    tw.put("embd", f((T, D)))
    for b in range(2):
        tw.put(f"blk.{b}.attn_in", f((T, D)))
        tw.put(f"blk.{b}.mixer_out", f((T, D)))
        tw.put(f"blk.{b}.streams", f((T, 3, D)))
    keys = np.tile(np.linspace(1.0, 0.0, E, dtype=np.float32), (T, 1))
    keys[:, K] = keys[:, K - 1] - keys_gap          # gap between the K-th and (K+1)-th selection score
    ids = np.tile(np.arange(K, dtype=np.int32), (T, 1))
    if flip_row is not None:
        ids[flip_row, K - 1] = K
    tw.put("blk.1.router_keys", keys)
    tw.put("blk.1.topk_ids", ids)
    tw.put("blk.1.topk_w", np.full((T, K), 0.25, dtype=np.float32))
    tw.put("final_h", f((T, D)))
    tw.put("logits", f((1, 100)), [T - 1], rows=[T - 1])
    tw.put("tokens", np.arange(T, dtype=np.int32), list(range(T)), rows=list(range(T)))
    tw.close()


class Args:
    cos, rel, tie, kl = 0.9999, 1e-2, 1e-4, 1e-4


class NcCompare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def compare(self, **test_kw):
        make_dump(self.d / "ref")
        make_dump(self.d / "test", **test_kw)
        return nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())

    def test_identical_dumps_pass(self):
        ok, lines = self.compare()
        self.assertTrue(ok, "\n".join(lines))
        self.assertIn("ALL GATES PASS", lines[-1])

    def test_small_noise_passes_and_large_noise_names_the_first_tap(self):
        ok, _ = self.compare(noise=1e-4)
        self.assertTrue(ok)
        ok, lines = self.compare(noise=0.1)
        self.assertFalse(ok)
        self.assertEqual(lines[-1], "FIRST FAILING TAP: embd")

    def test_a_router_flip_on_a_near_tie_is_not_a_failure(self):
        make_dump(self.d / "ref", keys_gap=5e-5)
        make_dump(self.d / "test", keys_gap=5e-5, flip_row=2)
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())
        self.assertTrue(ok, "\n".join(lines))
        self.assertTrue(any("near-tie" in ln for ln in lines))

    def test_a_router_flip_with_a_clear_gap_fails(self):
        ok, lines = self.compare(flip_row=2)
        self.assertFalse(ok)
        self.assertEqual(lines[-1], "FIRST FAILING TAP: blk.1.topk_ids")

    def test_rows_are_matched_by_position(self):
        # The test dump keeps only the last 3 positions: the comparison uses those rows of the reference.
        ok, lines = self.compare(rows=[3, 4, 5])
        self.assertTrue(ok, "\n".join(lines))
        self.assertTrue(any(ln.startswith("embd") and " 3 " in ln for ln in lines))

    def test_different_prompts_are_refused(self):
        make_dump(self.d / "ref")
        make_dump(self.d / "test")
        t = TapDump(self.d / "test")
        np.arange(1, 7, dtype=np.int32).tofile(t.dir / "tokens.bin")
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())
        self.assertFalse(ok)
        self.assertIn("not the same input", lines[0])

    def test_moe_ffn_out_is_synthesized_from_routed_and_shared(self):
        for side in ("ref", "test"):
            tw = TapWriter(self.d / side)
            tw.put("blk.0.routed_out", np.ones((2, 8), np.float32))
            tw.put("blk.0.shared_out", np.full((2, 8), 2.0, np.float32))
            if side == "ref":
                tw.put("blk.0.ffn_out", np.full((2, 8), 3.0, np.float32))
            tw.close()
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())
        self.assertTrue(ok, "\n".join(lines))
        self.assertTrue(any(ln.startswith("blk.0.ffn_out") and "ok" in ln for ln in lines))


if __name__ == "__main__":
    unittest.main()
