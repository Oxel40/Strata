#!/usr/bin/env python3
"""Build the NemoChonk imatrix calibration text (PLAN.md Q1): a public general calibration text plus code and docs
from this repo, some of it in Mistral's v15 chat format, so chat and reasoning tokens reach the experts too.

    python tools/nc_calib_text.py --general calibration_datav3.txt --out calib.txt [--repo-chars 90000]
                                  [--heldout heldout.txt --every 10]

--heldout: the text is cut into pieces of about 2,000 characters at line ends, and every --every'th piece goes to the
held-out file instead (for the sensitivity measurement, nc_qsens.py), so the imatrix never sees those tokens.

The quant quality set (data/quant_quality/v1) is held out: a repo file is skipped when any 80-character piece of a
quality text occurs in it. Files are taken in sorted order, so the same checkout gives the same text.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
QSET = HERE.parent / "data" / "quant_quality" / "v1"
SHINGLE = 80


def quality_pieces() -> list[str]:
    out = []
    for p in sorted(QSET.glob("*.txt")):
        t = p.read_text(encoding="utf-8")
        out += [t[i:i + SHINGLE] for i in range(0, max(1, len(t) - SHINGLE), SHINGLE // 2) if t[i:i + SHINGLE].strip()]
    return out


def repo_files(patterns: list[str]) -> list[pathlib.Path]:
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--", *patterns], capture_output=True, text=True, check=True)
    return [ROOT / f for f in sorted(r.stdout.split("\n")) if f and "bench-results" not in f and "quant_quality" not in f
            and "third_party" not in f]


def take(files: list[pathlib.Path], budget: int, pieces: list[str], per_file: int) -> list[tuple[str, str]]:
    got, n = [], 0
    for f in files:
        try:
            t = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if len(t) < 2000 or any(p in t for p in pieces):
            continue
        t = t[:per_file]
        got.append((str(f.relative_to(ROOT)), t))
        n += len(t)
        if n >= budget:
            break
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--general", required=True, help="a general calibration text (e.g. calibration_datav3.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-chars", type=int, default=90000)
    ap.add_argument("--heldout")
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    pieces = quality_pieces()
    code = take(repo_files(["engine/src/*.cpp", "engine/src/*.hpp", "terminal/*.py"])[::7], a.repo_chars // 2, pieces, 6000)
    docs = take(repo_files(["docs/*.md", "*.md"]), a.repo_chars // 2, pieces, 6000)
    parts = [pathlib.Path(a.general).read_text(encoding="utf-8")]
    for i, (name, t) in enumerate(code + docs):
        if i % 3 == 0:     # a third as chat turns: the user asks about the file, the answer quotes it after a short think
            parts.append(f"[INST]Explain what `{name}` does.[/INST][THINK]The user wants an explanation of {name}. "
                         f"I will quote the relevant part and describe it.[/THINK]Here is the file:\n\n{t}</s>")
        else:
            parts.append(t)
    text = "\n\n".join(parts)
    held = ""
    if a.heldout:
        pieces, i = [], 0
        while i < len(text):
            j = text.find("\n", i + 2000)
            j = len(text) if j < 0 else j + 1
            pieces.append(text[i:j])
            i = j
        held = "".join(x for k, x in enumerate(pieces) if k % a.every == a.every - 1)
        text = "".join(x for k, x in enumerate(pieces) if k % a.every != a.every - 1)
        pathlib.Path(a.heldout).write_text(held, encoding="utf-8")
        print(f"held out {len(held)} chars, sha256 {hashlib.sha256(held.encode()).hexdigest()}")
    pathlib.Path(a.out).write_text(text, encoding="utf-8")
    print(f"{len(code)} code + {len(docs)} docs files, {len(text)} chars, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
