#!/usr/bin/env python3
"""Tests for nc_full_kl.py on synthetic runs (no model, no GPU)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nc_full_kl as fk  # noqa: E402

V, N_CTX, N_CHUNK = 1000, 16, 3


def logsoftmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - (m + math.log(np.exp(x - m).sum()))


def write_engine(d: Path, name: str, toks: np.ndarray, logits: np.ndarray) -> Path:
    """An engine --score run over the windows: rows for positions 0..n_ctx-2 of each window."""
    tsv = d / f"{name}.tsv"
    lines, segs, rows = [], [], []
    for c in range(N_CHUNK):
        first = len(lines)
        for p in range(N_CTX - 1):
            lp = logsoftmax(logits[c, p])
            t = int(toks[c, p + 1])
            lines.append(f"{p}\t{t}\t{lp[t]:.6f}\t{int(np.argmax(lp))}\t0\t0\t0\t0")
            rows.append(lp.astype(np.float16))
        segs.append({"name": f"w{c}", "first_line": first, "end_line": len(lines)})
    tsv.write_text("\n".join(lines) + "\n")
    Path(str(tsv) + ".seg.json").write_text(json.dumps({"segments": segs}))
    with open(str(tsv) + ".lp16", "wb") as f:
        f.write(fk.LP16_MAGIC + np.array([V, 0], dtype=np.int32).tobytes() + np.stack(rows).tobytes())
    return tsv


def write_kld(d: Path, toks: np.ndarray, logits: np.ndarray) -> Path:
    """A _logits_ file as the format describes it: per scored row scale, min log-prob, then 16-bit codes."""
    path = d / "ref.kld"
    nv = 2 * ((V + 1) // 2) + 4
    first = N_CTX // 2
    with open(path, "wb") as f:
        f.write(fk.KLD_MAGIC + np.array([N_CTX, V, N_CHUNK], dtype=np.int32).tobytes() + toks.astype(np.int32).tobytes())
        for c in range(N_CHUNK):
            for p in range(first, N_CTX - 1):
                x = logits[c, p].astype(np.float32)
                mx = float(x.max())
                mn = max(float(x.min()), mx - 16.0)
                lse = math.log(np.exp(x.astype(np.float64) - mx).sum())
                scale = (mx - mn) / 65535.0
                row = np.zeros(nv, dtype=np.uint16)
                row[:4] = np.frombuffer(np.array([scale, mn - mx - lse], dtype=np.float32).tobytes(), dtype=np.uint16)
                q = np.where(x > mn, np.rint((x - mn) / scale), 0)
                row[4:4 + V] = q.astype(np.uint16)
                f.write(row.tobytes())
    return path


class FullKlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        self.toks = rng.integers(2, V, size=(N_CHUNK, N_CTX))
        self.toks[:, 0] = 1
        self.logits = rng.normal(0, 3, size=(N_CHUNK, N_CTX - 1, V))
        for c in range(N_CHUNK):                      # make the target likely, as in real text
            for p in range(N_CTX - 1):
                self.logits[c, p, self.toks[c, p + 1]] += 8.0

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_self_is_zero(self) -> None:
        a = fk.load_run(write_engine(self.d, "a", self.toks, self.logits))
        r = fk.compare(a, a, None)
        self.assertEqual(r["positions"], N_CHUNK * (N_CTX - 1))
        self.assertEqual(r["kl_mean"], 0.0)
        self.assertEqual(r["top1"], 1.0)
        self.assertAlmostEqual(r["ppl_ref"], r["ppl_test"], places=9)

    def test_kld_matches_engine_on_same_logits(self) -> None:
        eng = fk.load_run(write_engine(self.d, "a", self.toks, self.logits))
        kld = fk.load_run(write_kld(self.d, self.toks, self.logits))
        r = fk.compare(kld, eng, None)
        self.assertEqual(r["first_position"], N_CTX // 2)
        self.assertEqual(r["positions"], N_CHUNK * (N_CTX - 1 - N_CTX // 2))
        self.assertLess(abs(r["kl_mean"]), 1e-4)      # 16-bit codes and fp16 rows only
        self.assertEqual(r["top1"], 1.0)

    def test_kl_value_against_direct(self) -> None:
        rng = np.random.default_rng(9)
        other = self.logits + rng.normal(0, 0.3, size=self.logits.shape)
        a = fk.load_run(write_engine(self.d, "a", self.toks, self.logits))
        b = fk.load_run(write_engine(self.d, "b", self.toks, other))
        r = fk.compare(a, b, 0)
        want = []
        for c in range(N_CHUNK):
            for p in range(N_CTX - 1):
                la = logsoftmax(self.logits[c, p].astype(np.float16).astype(np.float64))
                lb = logsoftmax(other[c, p].astype(np.float16).astype(np.float64))
                m = la > fk.KL_CUT
                want.append(float(np.dot(np.exp(la[m]), la[m] - lb[m])))
        self.assertGreater(r["kl_mean"], 1e-3)
        self.assertLess(abs(r["kl_mean"] - float(np.mean(want))), 1e-3 * r["kl_mean"] + 1e-6)

    def test_different_text_is_refused(self) -> None:
        toks2 = self.toks.copy()
        toks2[1, 9] = (toks2[1, 9] + 1) % V
        a = fk.load_run(write_engine(self.d, "a", self.toks, self.logits))
        b = fk.load_run(write_engine(self.d, "b", toks2, self.logits))
        with self.assertRaises(SystemExit):
            fk.compare(a, b, 0)

    def test_prompts_put_bos_first(self) -> None:
        kld = write_kld(self.d, self.toks, self.logits)
        out = self.d / "in.txt"
        fk.main(["prompts", str(kld), str(out), "--bos", "1"])
        lines = out.read_text().splitlines()
        self.assertEqual(len(lines), N_CHUNK)
        ids = [int(x) for x in lines[2].split("\t")[1].split(",")]
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[1:], [int(x) for x in self.toks[2, 1:]])


if __name__ == "__main__":
    unittest.main()
