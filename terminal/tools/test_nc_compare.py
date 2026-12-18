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
    floor_factor = 1.5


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


class NcCompareFloor(unittest.TestCase):
    """--floor: gates relative to the BF16 noise floor (the serve-mode reference vs the fp32 one)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_floor(self, test_noise, floor_noise=0.05, **test_kw):
        make_dump(self.d / "ref")
        make_dump(self.d / "floor", noise=floor_noise, seed=1)
        make_dump(self.d / "test", noise=test_noise, seed=2, **test_kw)
        return nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args(), TapDump(self.d / "floor"))

    def test_error_at_the_floor_passes_and_well_above_it_fails(self):
        ok, lines = self.run_floor(0.05)            # rel about 5e-2: fails the absolute gate, but equals the floor
        self.assertTrue(ok, "\n".join(lines))
        ok, lines = self.run_floor(0.2)             # 4x the floor
        self.assertFalse(ok)
        self.assertEqual(lines[-1], "FIRST FAILING TAP: embd")

    def test_a_flip_where_the_floor_also_flips_is_allowed(self):
        make_dump(self.d / "ref")
        make_dump(self.d / "floor", flip_row=2)
        make_dump(self.d / "test", flip_row=2)
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args(), TapDump(self.d / "floor"))
        self.assertTrue(ok, "\n".join(lines))
        self.assertTrue(any("within the floor" in ln for ln in lines))

    def test_a_flip_the_floor_does_not_explain_fails(self):
        ok, lines = self.run_floor(0.0, floor_noise=0.0, flip_row=2)
        self.assertFalse(ok)
        self.assertEqual(lines[-1], "FIRST FAILING TAP: blk.1.topk_ids")

    def test_greedy_may_diverge_only_at_a_near_tie(self):
        for gap, want in ((0.05, True), (3.0, False)):
            for side in ("ref", "floor", "test"):
                tw = TapWriter(self.d / side)
                tw.put("logits", np.zeros((1, 10), np.float32), [5], rows=[5])
                g = np.array([7, 8, 9] if side != "test" else [7, 4, 4], np.int32)
                tw.put("greedy", g, [6, 7, 8], rows=[6, 7, 8])
                if side == "ref":
                    tw.put("greedy_gap", np.array([2.0, gap, 1.0], np.float32), [6, 7, 8], rows=[6, 7, 8])
                tw.close()
            ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args(), TapDump(self.d / "floor"))
            self.assertEqual(ok, want, "\n".join(lines))

    def test_forced_routing_compares_every_token(self):
        for side in ("ref", "test"):
            meta = {"forced_routing": "test"} if side == "ref" else {}
            tw = TapWriter(self.d / side, meta=meta)
            ids = np.array([[0, 1], [0, 1]], np.int32) if side == "ref" else np.array([[0, 1], [0, 2]], np.int32)
            tw.put("blk.0.router_keys", np.array([[1.0, 0.9, 0.89995], [1.0, 0.9, 0.89995]], np.float32))
            tw.put("blk.0.topk_ids", ids)
            tw.put("blk.0.routed_out", np.ones((2, 8), np.float32))
            tw.close()
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())
        self.assertTrue(ok, "\n".join(lines))
        row = next(ln for ln in lines if ln.startswith("blk.0.routed_out"))
        self.assertNotIn("skipped", row)
        self.assertIn(" 2 ", row)

    def test_forced_topk_w_is_paired_with_the_test_ids(self):
        # A forced reference's topk_w follow the test's ids (order 2, 0, 1); its own topk_ids tap is sorted (0, 1, 2).
        for side in ("ref", "test"):
            tw = TapWriter(self.d / side, meta={"forced_routing": "test"} if side == "ref" else {})
            tw.put("blk.0.topk_ids", np.array([[0, 1, 2]] if side == "ref" else [[2, 0, 1]], np.int32))
            tw.put("blk.0.topk_w", np.array([[0.5, 0.3, 0.2]], np.float32))
            tw.close()
        ok, lines = nc_compare.compare_one(TapDump(self.d / "ref"), TapDump(self.d / "test"), Args())
        self.assertTrue(ok, "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
