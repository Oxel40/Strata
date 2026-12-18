"""Compare the engine's Tekken tokenizer (nc_tekken.hpp) with mistral_common on fixed texts and a seeded fuzz set.

    python terminal/tools/nc_tokenizer_check.py --engine build-nc/strata-nemochonk --model MODEL_DIR [--fuzz 2000]

The engine runs `--tokenize IN OUT` (plain encoding, no BOS); mistral_common runs `encode(text, bos=False, eos=False)`
on the same texts. Prints the number of texts that differ and the first few differences; exit 0 when all agree.
Needs mistral_common (the converter venv has it) and only tekken.json from the model folder.
"""
from __future__ import annotations

import argparse
import pathlib
import random
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))

FIXED = [
    "Hello, world!", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\r\n", "\n\n\n", " ", "a",
    "1234567890 3.14159 1e-5 0x1F", "don't won't I'm you're", "CamelCaseIdentifier snake_case_name kebab-case",
    "Ünïcödé àccents ñ ß ø å", "Привет, мир!", "你好，世界。今天天气很好。", "こんにちは世界", "안녕하세요",
    "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "🙂🚀👨‍👩‍👧‍👦 emoji ✨", "[INST] not special [/INST] <s> </s>",
    "def f(x):\n    return x ** 2  # comment\n", "SELECT * FROM t WHERE a = 'b';", "<html><body>hi</body></html>",
    "https://example.com/path?q=1&r=2#frag", "e-mail: someone@example.org", "a\u00a0b\u2009c\u200bd", "\u0301combining",
]

POOLS = [
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \t\n\r", ".,;:!?'\"()[]{}<>/\\|@#$%^&*-_=+~`",
    "àáâäãåæçèéêëìíîïñòóôöõøœùúûüýÿßÀÉÖÜ", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "的一是不了人我在有他这中大来上国个到说们为子",
    "あいうえおかきくけこアイウエオカキクケコ", "가나다라마바사아자차카타파하", "αβγδεζηθικλμνξοπρστυφχψω",
    "🙂😀🚀✨👍🏽🔥💡🎉", "\u0300\u0301\u0302\u200d\u200b\u00a0\u2028\ufeff",
]


def fuzz(n: int, seed: int = 20261218) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.randint(1, 6)
        pools = [rng.choice(POOLS) for _ in range(k)]
        length = rng.randint(1, 80)
        out.append("".join(rng.choice(rng.choice(pools)) for _ in range(length)))
    return out


def engine_tokenize(engine: str, model: str, texts: list[str]) -> list[list[int]]:
    with tempfile.TemporaryDirectory() as d:
        inp, outp = pathlib.Path(d) / "in.hex", pathlib.Path(d) / "out.txt"
        inp.write_text("".join(t.encode("utf-8").hex() + "\n" for t in texts))
        subprocess.run([engine, "--model", model, "--tokenize", str(inp), str(outp)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lines = outp.read_text().split("\n")[: len(texts)]
    return [[int(x) for x in ln.split()] for ln in lines]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True, help="folder with tekken.json")
    ap.add_argument("--fuzz", type=int, default=2000)
    ap.add_argument("--prompts", action="store_true", help="also the M2 prompt texts (nc_prompts.py)")
    a = ap.parse_args(argv)
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    raw = MistralTokenizer.from_file(str(pathlib.Path(a.model) / "tekken.json")).instruct_tokenizer.tokenizer
    texts = list(FIXED)
    if a.prompts:
        import nc_prompts
        texts += [s for _, s in nc_prompts.SHORT] + [nc_prompts.CHINESE[1], nc_prompts.CODE[1], nc_prompts.long_text()]
    texts += fuzz(a.fuzz)
    ref = [raw.encode(t, bos=False, eos=False) for t in texts]
    eng = engine_tokenize(a.engine, a.model, texts)
    bad = [i for i in range(len(texts)) if ref[i] != eng[i]]
    print(f"{len(texts)} texts ({len(FIXED)} fixed, {a.fuzz} fuzz), {len(bad)} differ")
    for i in bad[:8]:
        j = next((k for k in range(min(len(ref[i]), len(eng[i]))) if ref[i][k] != eng[i][k]), min(len(ref[i]), len(eng[i])))
        print(f"  #{i} {texts[i][:60]!r}: first diff at {j}: ref {ref[i][j:j + 6]} engine {eng[i][j:j + 6]}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
