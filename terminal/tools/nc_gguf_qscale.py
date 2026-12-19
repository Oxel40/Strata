#!/usr/bin/env python3
"""Write Mistral's E4M3 round trip into a BF16 NemoChonk GGUF (CLAUDE.md rule 6).

    python tools/nc_gguf_qscale.py --model OFFICIAL_DIR --gguf IN.gguf --out OUT.gguf

llama.cpp's converter keeps the 104 `qscale_weight` linears (MQA, indexer q_b, dense FFN, shared expert, MTP) as raw
BF16. Mistral's serving path rounds them to E4M3 x their power-of-two 1x32 block scale at load, and the fp32 reference
and the engine's safetensors path do the same. Those values are exact in BF16, so this copies IN to OUT and overwrites
each such tensor's BF16 data with the rounded values. Quantizing OUT (Q8_0) then starts from what Mistral serves.

Every patched tensor is first checked to equal the checkpoint's raw BF16 bit for bit (so a converter permutation
cannot go unnoticed); a mismatch stops the tool. Only BF16 tensors are patched.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
sys.path.insert(0, str(HERE.parents[1] / "engine" / "third_party" / "strata-gguf-py"))
import nemochonk_ref as R  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader  # noqa: E402


def linear_names(cfg: R.Config) -> dict[str, str]:
    """GGUF tensor name -> checkpoint prefix, for the linears that can carry a qscale_weight."""
    out = {}
    for b, blk in enumerate(cfg.blocks):
        ms = f"layers.{blk['mixer_sub']}"
        out.update({f"blk.{b}.attn_q.weight": f"{ms}.attention.wq", f"blk.{b}.attn_k.weight": f"{ms}.attention.wk",
                    f"blk.{b}.attn_v.weight": f"{ms}.attention.wv", f"blk.{b}.attn_output.weight": f"{ms}.attention.wo",
                    f"blk.{b}.indexer.attn_q_b.weight": f"{ms}.attention.indexer.wq_b"})
        if blk.get("ffn_sub") is not None:
            fs = f"layers.{blk['ffn_sub']}"
            out.update({f"blk.{b}.ffn_up_shexp.weight": f"{fs}.shared_experts.w1",
                        f"blk.{b}.ffn_down_shexp.weight": f"{fs}.shared_experts.w2",
                        f"blk.{b}.ffn_up.weight": f"{fs}.ffn.ffn.w1", f"blk.{b}.ffn_down.weight": f"{fs}.ffn.ffn.w2"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the official checkpoint folder (params.json + safetensors)")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    cfg = R.Config(json.loads((model / "params.json").read_text()))
    st = R.SafeTensors(model)
    names = linear_names(cfg)
    if pathlib.Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    print(f"copying {a.gguf} -> {a.out}", flush=True)
    shutil.copyfile(a.gguf, a.out)
    rd = GGUFReader(a.out, "r+")
    patched = skipped = 0
    for t in rd.tensors:
        prefix = names.get(t.name)
        if prefix is None or prefix + ".qscale_weight" not in st:
            continue
        if t.tensor_type != GGMLQuantizationType.BF16:
            print(f"  skip {t.name}: {t.tensor_type.name}, not BF16")
            skipped += 1
            continue
        raw = st.raw(prefix + ".weight")                      # uint16 BF16 bits, (out, in)
        d = t.data.view(np.uint16) if t.data.dtype == np.uint8 else t.data   # gguf-py gives BF16 as raw bytes
        data = d.reshape(raw.shape) if d.size == raw.size else None
        if data is None or not np.array_equal(data.view(np.uint16), raw):
            raise SystemExit(f"{t.name}: GGUF data differs from {prefix}.weight (permuted or converted?)")
        w = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).float()
        q = R.e4m3_roundtrip(w, st.f32(prefix + ".qscale_weight")).to(torch.bfloat16)
        if not torch.equal(q.float(), R.e4m3_roundtrip(q.float(), st.f32(prefix + ".qscale_weight"))):
            raise SystemExit(f"{t.name}: rounded values are not a fixed point of the round trip")
        new = q.view(torch.int16).numpy().view(np.uint16)
        changed = int((new != raw).sum())
        data.view(np.uint16)[...] = new
        patched += 1
        print(f"  {t.name:36s} <- {prefix}: {changed}/{raw.size} values changed", flush=True)
    rd.data.flush()
    print(f"patched {patched} tensors, skipped {skipped}; {a.out}")
    return 0 if patched else 1


if __name__ == "__main__":
    sys.exit(main())
