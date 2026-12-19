#!/usr/bin/env python3
"""tools/nc_tiny_model.py - write a tiny random NemoChonk checkpoint (params.json + consolidated.safetensors).

Same per-head shapes as Mistral 5 Nano (GDP 24 x 128/64 with 3 Householder updates, DSA 16 x 256 MQA, indexer
4 x 128, wide residual with 3 streams, latent shortcut MoE, BF16 weights + F32 1x32 qscale_weight on the linears
Mistral scales, MXFP4 routed experts), but a small width, vocab and expert count, so the engine, the fp32 reference
(terminal/ref/nemochonk_ref.py) and llama.cpp can all run it in seconds.

    python terminal/tools/nc_tiny_model.py OUT_DIR --tekken official/tekken.json [--pattern M-*EME] [--dim 1024]
        [--experts 32] [--topk-dsa 64]

The weights are random but scaled so activations stay O(1) through the layers. `--topk-dsa` is the DSA indexer's
top-k: a prompt longer than it exercises the indexer (Nano's 2048 needs a 2k-token prompt).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

import numpy as np


def bf16_bytes(a: np.ndarray) -> bytes:
    """fp32 -> bf16 (round to nearest even) as raw little-endian bytes."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


def bf16_round(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.view(np.float32)


class Writer:
    def __init__(self):
        self.items: list[tuple[str, str, tuple, bytes]] = []

    def add(self, name: str, dtype: str, shape: tuple, data: bytes) -> None:
        self.items.append((name, dtype, tuple(int(s) for s in shape), data))

    def bf16(self, name: str, a: np.ndarray) -> None:
        self.add(name, "BF16", a.shape, bf16_bytes(a))

    def f32(self, name: str, a: np.ndarray) -> None:
        self.add(name, "F32", a.shape, np.ascontiguousarray(a, dtype=np.float32).tobytes())

    def u8(self, name: str, a: np.ndarray) -> None:
        self.add(name, "U8", a.shape, np.ascontiguousarray(a, dtype=np.uint8).tobytes())

    def save(self, path: pathlib.Path) -> None:
        header, off = {}, 0
        for name, dt, shape, data in self.items:
            header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
            off += len(data)
        header["__metadata__"] = {"format": "pt"}
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _, _, _, data in self.items:
                f.write(data)


def qscale_for(w: np.ndarray) -> np.ndarray:
    """Power-of-two 1x32 block scales with amax/scale <= 448 (an E4M3 MXFP8 scale), F32 [out, in/32]."""
    blocks = np.abs(bf16_round(w)).reshape(w.shape[0], w.shape[1] // 32, 32).max(-1)
    e = np.ceil(np.log2(np.maximum(blocks, 1e-30) / 448.0))
    return np.power(2.0, e).astype(np.float32)


def mxfp4_random(rng, n: int, k: int, scale_exp: int) -> tuple[np.ndarray, np.ndarray]:
    """Random MXFP4 weight: (n, k/2) uint8 codes (low nibble first) and (n, k/32) E8M0 scales near 2^scale_exp."""
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    scales = (127 + scale_exp + rng.integers(-1, 2, size=(n, k // 32))).astype(np.uint8)
    return packed, scales


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--pattern", default="M-*EME")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=2048, help="dense FFN hidden size")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--expert-hidden", type=int, default=512)
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--topk-dsa", type=int, default=64)
    ap.add_argument("--conv-shape", choices=("c4", "c14"), default="c4", help="conv weight [C,4] or [C,1,4]")
    ap.add_argument("--tekken", help="tekken.json to truncate to --vocab (the engine and llama.cpp's converter need one)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--peaked-output", type=int, default=0, help="scale up this many output rows (MTP tests)")
    ap.add_argument("--mtp-identity", action="store_true", help="mtp_linear passes the token embedding through")
    ap.add_argument("--mtp", type=int, default=0, help="add an MTP layer with this draft depth (params.json mtp.depth)")
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D, V = a.dim, a.vocab
    H, KD, VD, HH, CONV = 24, 128, 64, 3, 4
    NH, HD = 16, 256
    IH, ID = 4, 128
    R = 3
    pat = a.pattern
    w = Writer()

    def lin(name, n_out, n_in, qscale=False, gain=1.0):
        m = rng.standard_normal((n_out, n_in)).astype(np.float32) * (gain / np.sqrt(n_in))
        w.bf16(name + ".weight", m)
        if qscale:
            w.f32(name + ".qscale_weight", qscale_for(m))

    def norm(name, n):
        w.bf16(name, 1.0 + 0.1 * rng.standard_normal(n).astype(np.float32))

    def conn(prefix, reader_only=False):
        w.bf16(prefix + (".reader.read_logit" if not reader_only else ".read_logit"), rng.standard_normal(R).astype(np.float32))
        if not reader_only:
            w.bf16(prefix + ".writer.write_logit", -2.0 + 0.5 * rng.standard_normal(R).astype(np.float32))
            w.bf16(prefix + ".writer.discount.retention_logit", 4.0 + rng.standard_normal(R).astype(np.float32))

    def dsa(ap_):
        lin(ap_ + ".wq", NH * HD, D, qscale=True)
        lin(ap_ + ".wk", HD, D, qscale=True)
        lin(ap_ + ".wv", HD, D, qscale=True)
        lin(ap_ + ".wo", D, NH * HD, qscale=True, gain=0.5)
        ip = ap_ + ".indexer"
        norm(ip + ".q_input_norm.weight", D)
        w.bf16(ip + ".q_input_norm.bias", 0.1 * rng.standard_normal(D).astype(np.float32))
        lin(ip + ".wq_b", IH * ID, D, qscale=True)
        lin(ip + ".wk", ID, D)
        lin(ip + ".weights_proj", IH, D)
        norm(ip + ".k_norm.weight", ID)
        w.bf16(ip + ".k_norm.bias", 0.1 * rng.standard_normal(ID).astype(np.float32))

    def moe(q, streams):
        norm(q + ".ffn_norm.weight", D)
        if streams:
            conn(q + ".ffn_connection")
            conn(q + ".shortcut_moe_reader", reader_only=True)
        norm(q + ".shortcut_moe_pre_norm.weight", D)
        lin(q + ".gate", a.experts, D, gain=2.0)
        w.f32(q + ".router_biases", (0.02 * rng.standard_normal(a.experts)).astype(np.float32))
        lin(q + ".routed_expert_down_proj", a.latent, D)
        norm(q + ".routed_expert_norm.weight", a.latent)
        lin(q + ".routed_expert_up_proj", D, a.latent, gain=0.5)
        lin(q + ".shared_experts.w1", a.expert_hidden, D, qscale=True)
        lin(q + ".shared_experts.w2", D, a.expert_hidden, qscale=True, gain=0.5)
        # E2M1 codes average |x| ~2.4: choose the scale so w1 ~ 1/sqrt(latent), w2 ~ 1/sqrt(expert_hidden)
        e1 = int(np.round(np.log2(1.0 / (2.4 * np.sqrt(a.latent)))))
        e2 = int(np.round(np.log2(0.5 / (2.4 * np.sqrt(a.expert_hidden)))))
        for e in range(a.experts):
            wp, ws = mxfp4_random(rng, a.expert_hidden, a.latent, e1)
            w.u8(f"{q}.experts.{e}.w1.weight", wp)
            w.u8(f"{q}.experts.{e}.w1.weight_scale", ws)
            wp, ws = mxfp4_random(rng, a.latent, a.expert_hidden, e2)
            w.u8(f"{q}.experts.{e}.w2.weight", wp)
            w.u8(f"{q}.experts.{e}.w2.weight_scale", ws)

    w.bf16("tok_embeddings.weight", rng.standard_normal((V, D)).astype(np.float32))
    sharing = []
    mixer_of = None
    for i, c in enumerate(pat):
        p = f"layers.{i}"
        sharing.append("full" if c == "*" else "off")
        if c in "M*":
            mixer_of = i
            norm(p + ".attention_norm.weight", D)
            conn(p + ".attention_connection")
        if c == "M":
            ap_ = p + ".attention"
            lin(ap_ + ".wq", H * KD, D)
            lin(ap_ + ".wk", H * HH * KD, D)
            lin(ap_ + ".wv", H * HH * VD, D)
            lin(ap_ + ".wo_gate", H * VD, D)
            lin(ap_ + ".w_beta", H * HH, D)
            lin(ap_ + ".w_decay", H, D)
            lin(ap_ + ".wo", D, H * VD, gain=0.5)
            for nm, ch in (("q", H * KD), ("k", H * HH * KD), ("v", H * HH * VD)):
                cw = 0.5 * rng.standard_normal((ch, CONV)).astype(np.float32)
                w.bf16(f"{ap_}.{nm}_conv1d.weight", cw if a.conv_shape == "c4" else cw.reshape(ch, 1, CONV))
            w.bf16(ap_ + ".decay.A_log", np.log(rng.uniform(1.0, 16.0, H)).astype(np.float32))
            w.bf16(ap_ + ".decay.dt_bias", (-2.0 + rng.standard_normal(H)).astype(np.float32))
            norm(ap_ + ".o_norm.weight", H * VD)
        elif c == "*":
            dsa(p + ".attention")
        elif c == "-":
            norm(p + ".ffn_norm.weight", D)
            conn(p + ".ffn_connection")
            lin(p + ".ffn.ffn.w1", a.hidden, D, qscale=True)
            lin(p + ".ffn.ffn.w2", D, a.hidden, qscale=True, gain=0.5)
        elif c == "E":
            moe(f"layers.{mixer_of}", streams=True)   # a MoE is stored under its mixer's index, as in the checkpoint
        else:
            raise SystemExit(f"bad pattern char {c!r}")
    if a.mtp:                                  # one DSA + MoE layer on a single stream, as mtp_layers.0 in the checkpoint
        q = "mtp_layers.0"
        norm(q + ".attention_norm.weight", D)
        dsa(q + ".attention")
        moe(q, streams=False)
        norm("mtp_norm_e.weight", D)
        norm("mtp_norm_h.weight", D)
        if a.mtp_identity:
            # pass the next token's embedding through: the draft is then the head applied to that embedding, which
            # agrees with the main model where its own layers move h little, and near-ties give partial accepts
            m = np.concatenate([np.eye(D, dtype=np.float32), np.zeros((D, D), np.float32)], axis=1)
            m += 0.02 * rng.standard_normal((D, 2 * D)).astype(np.float32) / np.sqrt(2 * D)
            w.bf16("mtp_linear.weight", m)
            w.f32("mtp_linear.qscale_weight", qscale_for(m))
        else:
            lin("mtp_linear", D, 2 * D, qscale=True)
        norm("mtp_norm.weight", D)
    norm("norm.weight", D)
    w.bf16("wide_residual_readout.read_logit", rng.standard_normal(R).astype(np.float32))
    if a.peaked_output:
        # K rows dominate the head, so greedy picks among K tokens and an MTP draft is right part of the time: every
        # acceptance length occurs, and a wrong state after a rollback shows up as a different later choice.
        m = rng.standard_normal((V, D)).astype(np.float32) / np.sqrt(D)
        rows = rng.choice(np.arange(1000, V), a.peaked_output, replace=False)
        m[rows] *= 8.0
        w.bf16("output.weight", m)
    else:
        lin("output", V, D)
    w.save(out / "consolidated.safetensors")

    params = {
        "dim": D, "n_layers": len(pat), "head_dim": HD, "hidden_dim": a.hidden, "n_heads": NH, "n_kv_heads": 1,
        "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": V, "tied_embeddings": False,
        "max_position_embeddings": 65536, "nope": "nope",
        "dsa": {"topk": a.topk_dsa, "n_heads": IH, "head_dim": ID, "rope_head_dim": 0, "match_nope": True,
                "ssmax_scaling": False, "norm_eps": 1e-06, "sharing": ",".join(sharing), "fp8_indexer": True,
                "fp8_kv_cache": True},
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0,
                "num_experts": a.experts, "num_experts_per_tok": a.topk, "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": a.expert_hidden,
                "num_shared_experts": 1, "expert_latent_dim": a.latent, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "hybrid_layer_pattern": pat, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": H, "n_v_heads": H, "qk_head_dim": KD, "v_head_dim": VD, "conv_kernel_size": CONV,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": HH},
        "residual": {"residual_discount": None, "wide_residual": {"num_residuals": R, "wide_embedding": False,
                     "write_init_scale": 0.01, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
                         "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True, "block_size_out": 1,
                         "block_size_in": 32, "quantize_kv_a": False, "qformat_act": "fp8_e4m3",
                         "quantize_attn_projections": True, "quantize_indexer_q_projection": True},
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if a.mtp:
        params["mtp"] = {"n_layers": 1, "depth": a.mtp, "ragged_attention": None, "target_activation_layers": "-1",
                         "norm_strategy": "megatron", "dspark": None, "is_moe": True, "nope": "nope",
                         "shortcut_moe": True,
                         "dsa": {"topk": a.topk_dsa, "n_heads": IH, "head_dim": ID, "rope_head_dim": 0,
                                 "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-06, "sharing": None,
                                 "fp8_indexer": True, "fp8_kv_cache": False}}
    (out / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    if a.tekken:
        tk = json.loads(pathlib.Path(a.tekken).read_text())
        n_special = tk["config"]["default_num_special_tokens"]
        if V <= n_special:
            raise SystemExit(f"--vocab must exceed the {n_special} special tokens")
        tk["vocab"] = tk["vocab"][: V - n_special]
        tk["config"]["num_vocab_tokens"] = V
        tk["config"]["default_vocab_size"] = V
        (out / "tekken.json").write_text(json.dumps(tk, ensure_ascii=False))
    size = (out / "consolidated.safetensors").stat().st_size
    print(f"wrote {out} ({len(w.items)} tensors, {size / 2**20:.1f} MiB, pattern {pat})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
