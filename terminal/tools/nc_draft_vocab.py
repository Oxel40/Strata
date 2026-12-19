#!/usr/bin/env python3
"""Rank token ids by frequency for the NemoChonk MTP draft head (strata-nemochonk --mtp-draft-ids).

    python terminal/tools/nc_draft_vocab.py --engine BUILD/strata-nemochonk --model MODEL_DIR --out draft-ids.txt \\
        [--max 16384] [--file-chars 40000] PATH...

Each PATH is a text file or a directory (walked for source and text files, in sorted order). The texts are cut at
--file-chars, tokenized with the engine's own tokenizer (`--tokenize`, which needs only tekken.json in MODEL_DIR),
and the ids are written most frequent first, one per line, at most --max of them. With --check, every fourth text is
held out and the coverage of the held-out tokens by the top 4096 / 8192 / 16384 ids is printed.

The draft head only proposes tokens: the verify pass reads the full output matrix, so this list changes speed
(MTP acceptance), never the output.
"""
from __future__ import annotations

import argparse
import collections
import pathlib
import subprocess
import sys
import tempfile

EXTS = {".txt", ".md", ".rst", ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".js", ".ts", ".tsx", ".json",
        ".toml", ".yaml", ".yml", ".sh", ".html", ".css", ".go", ".rs", ".java", ".cmake"}


def texts(paths: list[str], file_chars: int) -> list[str]:
    out = []
    for p in map(pathlib.Path, paths):
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in EXTS)
        for f in files:
            try:
                t = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            # long files (a calibration text) are cut into pieces so one file does not dominate the held-out split
            for i in range(0, len(t), file_chars):
                piece = t[i:i + file_chars]
                if piece.strip():
                    out.append(piece)
    return out


def tokenize(engine: str, model: str, items: list[str]) -> list[list[int]]:
    with tempfile.TemporaryDirectory() as d:
        src, dst = pathlib.Path(d, "in.txt"), pathlib.Path(d, "out.txt")
        src.write_text("".join(t.encode("utf-8").hex() + "\n" for t in items))
        subprocess.run([engine, "--model", model, "--tokenize", str(src), str(dst)], check=True,
                       stdout=subprocess.DEVNULL)
        rows = [l for l in dst.read_text().split("\n") if l.strip()]
    if len(rows) != len(items):
        sys.exit(f"tokenizer returned {len(rows)} rows for {len(items)} texts")
    return [[int(x) for x in r.replace(",", " ").split()] for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=16384)
    ap.add_argument("--file-chars", type=int, default=40000)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()

    items = texts(a.paths, a.file_chars)
    if not items:
        sys.exit("no texts found")
    ids = tokenize(a.engine, a.model, items)
    if a.check:
        train = [x for i, v in enumerate(ids) if i % 4 for x in v]
        test = [x for i, v in enumerate(ids) if i % 4 == 0 for x in v]
        rank = [t for t, _ in collections.Counter(train).most_common()]
        for n in (4096, 8192, 16384):
            s = set(rank[:n])
            print(f"held-out coverage, top {n:5d}: {100 * sum(x in s for x in test) / max(1, len(test)):.2f}%")
    counts = collections.Counter(x for v in ids for x in v)
    top = [t for t, _ in counts.most_common(a.max)]
    pathlib.Path(a.out).write_text("".join(f"{t}\n" for t in top))
    print(f"{len(items)} texts, {sum(map(len, ids))} tokens, {len(counts)} distinct ids; wrote {len(top)} to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
