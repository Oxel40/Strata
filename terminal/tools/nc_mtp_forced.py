"""NemoChonk M5 check (tiny model). Usage: python tools/nc_mtp_forced.py DUMP_PARENT MODEL_PARENT

Teacher-force the fp32 reference along each engine greedy sequence (--score-out); list the steps where the engine's
pick is not the reference's argmax, with the reference's log-prob gap between its argmax and the engine's pick."""
import glob
import hashlib
import subprocess
import sys

sys.path.insert(0, "terminal/ref")
from nc_taps import TapDump  # noqa: E402

S, N = sys.argv[1], sys.argv[2]
prompts = ["1,1500", "1,17,256,1000,2000", "1,3000,3001,3002,3003,3004"]
key = {hashlib.md5((p + "\n").encode()).hexdigest()[:6]: p for p in prompts}
worst = 0.0
for d in sorted(glob.glob(f"{S}/m5d-*")):
    if d.endswith("-ref.tsv") or d.endswith(".json"):
        continue
    name = d.rsplit("/", 1)[1]
    parts = name.split("-")              # m5d-K-a-b or m5d-a-b (the 1,1500 runs)
    p = key[parts[1]] if len(parts) == 4 else "1,1500"
    prompt = [int(x) for x in p.split(",")]
    g = [int(x) for x in TapDump(d).get("greedy").ravel()]
    toks = prompt + g
    out = d + "-ref.tsv"
    subprocess.run(["python3", "terminal/ref/nemochonk_ref.py", "--model", f"{N}/tiny-mtp", "--tokens",
                    ",".join(map(str, toks)), "--gen", "0", "--score-out", out], check=True, capture_output=True)
    rows = [r.split("\t") for r in open(out).read().splitlines()]
    bad = []
    for r in rows:
        pos, tgt, lt, am, la = int(r[0]), int(r[1]), float(r[2]), int(r[3]), float(r[4])
        if pos < len(prompt) - 1:
            continue
        if am != tgt:
            bad.append((pos - len(prompt) + 1, la - lt))
    mx = max((b for _, b in bad), default=0.0)
    worst = max(worst, mx)
    print(f"{p:26s} {name[-3:]:4s} steps {len(g)}  not ref argmax: {len(bad):2d}  max gap {mx:.4f}  "
          f"{[(i, round(x, 4)) for i, x in bad[:5]]}")
print(f"worst gap {worst:.4f}")
