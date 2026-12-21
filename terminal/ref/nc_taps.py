"""ref/nc_taps.py - the tap-dump format shared by the NemoChonk reference, the engine and nc_compare.

A dump is one directory per prompt:

    manifest.json   {"format": "nc-taps-1", "taps": {name: {"file", "dtype", "shape", "rows"}}, "meta": {...}}
    <name>.bin      raw little-endian array, C order; dtype "f32" or "i32"

`rows` lists the token positions the tap holds (its first axis), so a dump that keeps only some rows of a long
prompt can still be compared row by row. The engine writes the same files (`strata-nemochonk --dump-taps DIR`,
engine/src/nemochonk/nc_taps.hpp), so this module has no torch dependency.

Tap names (block index b counts the fused mixer + FFN blocks, 40 in Nano, not the 72 sublayers):

    embd                       [T, dim]        token embedding
    blk.<b>.moe_in             [T, dim]        shortcut read + shortcut_moe_pre_norm (MoE blocks, read before the mixer)
    blk.<b>.attn_in            [T, dim]        mixer read + attention_norm
    blk.<b>.mixer_out          [T, dim]        GDP or DSA output (after wo)
    blk.<b>.mixer_streams      [T, R, dim]     streams after the mixer's write
    blk.<b>.ffn_in             [T, dim]        FFN read + ffn_norm (blocks with an FFN)
    blk.<b>.router_logits      [T, E]          fp32 router logits
    blk.<b>.router_keys        [T, E]          selection scores, sigmoid(logits) + bias (reference only; near-ties)
    blk.<b>.topk_ids           [T, K]          i32, ordered by selection score, highest first
    blk.<b>.topk_w             [T, K]          routing weights (normalized, x routed_scale), same order
    blk.<b>.routed_out         [T, dim]        latent_up(RMSNorm(sum w * expert)), before adding the shared expert
    blk.<b>.shared_out         [T, dim]        shared expert output
    blk.<b>.ffn_out            [T, dim]        what the FFN writes: routed + shared, or the dense FFN output
                                               (the engine writes it for dense FFNs only; nc_compare adds routed + shared)
    blk.<b>.streams            [T, R, dim]     streams at the end of the block
    final_h                    [T, dim]        readout + final norm
    logits                     [T, V]          fp32 logits (usually only the last row)
    tokens                     [T]             i32 prompt token ids
    greedy                     [N]             i32 greedy tokens after the prompt (rows = their positions)
    greedy_gap                 [N]             f32 reference only: top-1 minus top-2 logit at each greedy step
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

FORMAT = "nc-taps-1"
_DTYPES = {"f32": np.float32, "i32": np.int32}


class TapWriter:
    """Collects taps for one prompt and writes them to a directory."""

    def __init__(self, out_dir: str | pathlib.Path, rows: list[int] | None = None, meta: dict | None = None):
        self.dir = pathlib.Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows = rows          # None = every row the caller passes
        self.taps: dict[str, dict] = {}
        self.meta = dict(meta or {})

    def put(self, name: str, array, positions: list[int] | None = None, rows: list[int] | None = None) -> None:
        """Store `array` (first axis = token positions `positions`). Keeps only `rows` (or the writer's rows)."""
        a = np.asarray(array)
        if a.dtype.kind == "f":
            a, dt = a.astype(np.float32, copy=False), "f32"
        elif a.dtype.kind in "iu":
            a, dt = a.astype(np.int32, copy=False), "i32"
        else:
            raise TypeError(f"tap {name}: unsupported dtype {a.dtype}")
        if positions is None:
            positions = list(range(a.shape[0]))
        keep = rows if rows is not None else self.rows
        if keep is not None:
            idx = [i for i, p in enumerate(positions) if p in set(keep)]
            a = a[idx]
            positions = [positions[i] for i in idx]
        fn = name + ".bin"
        np.ascontiguousarray(a).tofile(self.dir / fn)
        self.taps[name] = {"file": fn, "dtype": dt, "shape": list(a.shape), "rows": list(positions)}

    def close(self) -> None:
        manifest = {"format": FORMAT, "taps": self.taps, "meta": self.meta}
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


class TapDump:
    """Reads a dump written by TapWriter or by the engine."""

    def __init__(self, path: str | pathlib.Path):
        self.dir = pathlib.Path(path)
        m = json.loads((self.dir / "manifest.json").read_text())
        if m.get("format") != FORMAT:
            raise ValueError(f"{self.dir}: not an {FORMAT} dump (format={m.get('format')!r})")
        self.taps: dict[str, dict] = m["taps"]
        self.meta: dict = m.get("meta", {})

    def names(self) -> list[str]:
        return list(self.taps)

    def rows(self, name: str) -> list[int]:
        return self.taps[name]["rows"]

    def get(self, name: str) -> np.ndarray:
        t = self.taps[name]
        a = np.fromfile(self.dir / t["file"], dtype=_DTYPES[t["dtype"]])
        return a.reshape(t["shape"])
