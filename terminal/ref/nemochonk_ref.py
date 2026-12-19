"""ref/nemochonk_ref.py - fp32 CPU reference for Mistral 5 NemoChonk (Nano-95B-A7B and same-arch tiny models).

Written from Mistral's vLLM model code (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d,
vllm/models/mistral/mistral_large5/nvidia: model.py, wide_residual.py, gdp.py, gdp_log_decay.py, moe.py, mlp.py,
sparse_mqa.py, indexer.py; vllm/models/mistral/common/layer_pattern.py; vllm/transformers_utils/configs/mistral.py),
not from the Strata engine. It reads the consolidated safetensors + params.json directly (no `safetensors`
package) and loads weights lazily: one tensor at a time, routed experts only when a token selects them.

    python terminal/ref/nemochonk_ref.py --model DIR --tokens 1,1234,567 --out dumps/ref/p0 [--gen 64]
    python terminal/ref/nemochonk_ref.py --model DIR --prompts prompts.json --out dumps/ref

Numerics:

* `--rounding fp32` (default): every activation stays fp32; weights are the stored BF16 values.
* `--rounding serve`: BF16 at the points where vLLM rounds (BF16 streams, linear outputs, norm outputs, the
  routed experts' clamp). Useful to see how much of an engine-vs-reference gap is plain BF16 rounding.
* The 104 `qscale_weight` linears are E4M3-rounded with their 1x32 block scales, as `quantize_weight_to_mxfp8`
  does at load (CLAUDE.md rule 6). `--no-qscale` keeps raw BF16 (llama.cpp's choice).
* `--act-mxfp8`: also quantize the inputs of those linears to MXFP8 per 32 values, as vLLM's MXFP8 GEMMs do
  (params.json `quantization.qdynamic_act`). Off by default: it is not part of the 2026-12-18 decision.
* Not emulated: the fp8 DSA KV cache and the fp8 indexer (both "fp8_* : true" in params.json).

Taps follow ref/nc_taps.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import pathlib
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from nc_taps import TapDump, TapWriter  # noqa: E402

torch.set_grad_enabled(False)

# ----------------------------------------------------------------------------------------------- weights


class SafeTensors:
    """Lazy reader for a folder of safetensors files (consolidated*.safetensors or *.safetensors)."""

    _NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8, "I32": np.int32,
           "F8_E4M3": np.uint8, "I64": np.int64}

    def __init__(self, model_dir: pathlib.Path):
        files = sorted(model_dir.glob("consolidated*.safetensors")) or sorted(model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {model_dir}")
        self.where: dict[str, tuple] = {}
        for path in files:
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            base = 8 + n
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                s, e = info["data_offsets"]
                self.where[name] = (path, info["dtype"], tuple(info["shape"]), base + s, e - s)

    def __contains__(self, name: str) -> bool:
        return name in self.where

    def shape(self, name: str) -> tuple:
        return self.where[name][2]

    def raw(self, name: str) -> np.ndarray:
        path, dt, shape, off, size = self.where[name]
        npdt = np.dtype(self._NP[dt])
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=off, shape=(size,))
        return np.array(mm).view(npdt).reshape(shape)

    def f32(self, name: str) -> torch.Tensor:
        dt = self.where[name][1]
        a = self.raw(name)
        if dt == "BF16":
            return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).float()
        if dt == "F8_E4M3":
            return torch.from_numpy(a).view(torch.float8_e4m3fn).float()
        return torch.from_numpy(a.astype(np.float32))

    def u8(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.raw(name))


_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def act_q8_1(x: torch.Tensor) -> torch.Tensor:
    """BF16 round, then ggml's Q8_1 per 32 values along the last axis (d = amax/127, q = round(x/d)): how the engine
    feeds activations to K-quant / i-quant expert kernels. --act-q8 models it for GGUF-quantized experts."""
    x = x.to(torch.bfloat16).float()
    shp = x.shape
    b = x.reshape(-1, 32)
    d = b.abs().amax(-1, keepdim=True) / 127.0
    q = torch.where(d > 0, torch.round(b / torch.where(d > 0, d, torch.ones_like(d))), torch.zeros_like(b))
    return (q * d).reshape(shp)


def dequant_mxfp4(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """(N, K/2) uint8 E2M1 pairs (low nibble = even column) + (N, K/32) E8M0 -> (N, K) fp32."""
    n, half = w.shape
    w = w.to(torch.int64)
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(n, half * 2)
    vals = _FP4[codes]
    s = torch.pow(2.0, scale.to(torch.float32) - 127.0)
    return vals * s.repeat_interleave(32, dim=1)


def e4m3_roundtrip(w: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """`quantize_weight_to_mxfp8` + dequant: w / s, clamp to +-448, round to E4M3 (RTNE), times s."""
    m, n = qscale.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    s = qscale.float().view(m, 1, n, 1)
    q = (w.view(m, bm, n, bn) / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).reshape_as(w)


def mxfp8_act(x: torch.Tensor) -> torch.Tensor:
    """Dynamic MXFP8 quantize-dequantize of activations per 32 values (wide_residual.py's _rms_norm_store)."""
    shp = x.shape
    y = x.reshape(-1, shp[-1] // 32, 32).float()
    amax = y.abs().amax(-1) / 448.0
    bits = amax.contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    round_up = (man != 0) & ((exp != 0) | (man > 0x400000))
    e8 = torch.clamp(exp + round_up.to(torch.int32), max=254)
    scale = torch.pow(2.0, e8.float() - 127.0)
    inv = torch.where(e8 == 0, torch.zeros_like(scale), 1.0 / scale)
    q = (y * inv[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale[..., None]).reshape(shp)


# ----------------------------------------------------------------------------------------------- config


def parse_pattern(pattern: str):
    """vLLM's parse_hybrid_layer_pattern + blocks_of_sublayers: blocks of one mixer (M | *) and <= 1 FFN (- | E)."""
    blocks = []      # [{"mixer": "gdp"|"dsa", "mixer_sub": i, "ffn": None|"dense"|"moe", "ffn_sub": j}]
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append({"mixer": "gdp" if c == "M" else "dsa", "mixer_sub": i, "ffn": None, "ffn_sub": None})
        elif c in "-E" and blocks and blocks[-1]["ffn"] is None:
            # Checkpoint names use pattern positions, but a MoE ('E') is stored under its mixer's index
            # (layers.<mixer>.gate / .experts / .ffn_norm ...); only dense FFNs ('-') have their own index.
            blocks[-1]["ffn"] = "dense" if c == "-" else "moe"
            blocks[-1]["ffn_sub"] = i if c == "-" else blocks[-1]["mixer_sub"]
        else:
            raise ValueError(f"unexpected {c!r} at {i} in hybrid_layer_pattern {pattern!r}")
    return blocks


class Config:
    def __init__(self, params: dict):
        p = params
        self.dim = p["dim"]
        self.vocab = p["vocab_size"]
        self.eps = p["norm_eps"]
        self.n_heads = p["n_heads"]
        self.n_kv_heads = p["n_kv_heads"]
        self.head_dim = p["head_dim"]
        self.hidden_dim = p["hidden_dim"]
        self.pattern = p["hybrid_layer_pattern"]
        if len(self.pattern) != p["n_layers"]:
            raise ValueError("hybrid_layer_pattern length != n_layers")
        self.blocks = parse_pattern(self.pattern)
        self.clamp = float(p["squared_relu_tanh_clamp_scale"])
        self.logits_fp32 = bool(p.get("unemb_logits_in_fp32", False))
        g = p["gdp"]
        if g["n_qk_heads"] != g["n_v_heads"] or g["output_gate"] != "mamba2" or g["decay"]["activation"] != "softplus":
            raise ValueError(f"unsupported gdp config {g}")
        self.g_heads, self.g_k, self.g_v = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"]
        self.g_conv, self.g_hh = g["conv_kernel_size"], g["num_householder"]
        self.g_lower = g["decay"].get("lower_bound")
        wr = p["residual"]["wide_residual"]
        self.R = wr["num_residuals"]
        self.max_forget = float(wr["retention"]["max_forget"])
        m = p["moe"]
        self.n_exp, self.topk = m["num_experts"], m["num_experts_per_tok"]
        self.routed_scale = float(m.get("routed_scale", 1.0))
        self.exp_hidden, self.latent = m["expert_hidden_dim"], m["expert_latent_dim"]
        self.n_shared = m.get("num_shared_experts", 1)
        self.bias_space = m.get("router_bias_space", "score")
        if m.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID":
            raise ValueError("only NORMALIZED_SIGMOID routing is implemented")
        for k, want in (("shortcut_moe_pos1", True), ("expert_latent_rms_norm", True)):
            if m.get(k) != want:
                raise ValueError(f"moe.{k} must be {want}")
        d = p.get("dsa") or {}
        self.idx_topk = d.get("topk")
        self.idx_heads, self.idx_dim = d.get("n_heads"), d.get("head_dim")
        self.idx_eps = float(d.get("norm_eps", 1e-6))
        if d.get("rope_head_dim", 0) or p.get("nope", "nope") != "nope":
            raise ValueError("RoPE in DSA is not implemented (Nano is NoPE)")
        sharing = d.get("sharing")
        n_sub = len(self.pattern)
        modes = []
        if sharing is not None:
            parts = sharing.split(",")
            parts = (parts * math.ceil(n_sub / len(parts)))[:n_sub]
            modes = [{"full": "F", "shared": "S", "off": "D"}[x] for x, c in zip(parts, self.pattern) if c in "M*"]
        for bi, b in enumerate(self.blocks):
            if b["mixer"] == "dsa":
                mode = modes[bi] if modes else "F"
                b["sparse"] = self.idx_topk is not None and mode in ("F", "S")
                b["indexer"] = self.idx_topk is not None and mode == "F"


# ----------------------------------------------------------------------------------------------- model


class Num:
    """Rounding policy (fp32 or vLLM's BF16 points) and the qscale/activation-quant switches."""

    def __init__(self, rounding: str, qscale: bool, act_mxfp8: bool):
        self.serve = rounding == "serve"
        self.qscale = qscale
        self.act_mxfp8 = act_mxfp8

    def r(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.bfloat16).float() if self.serve else x


class State:
    """Per-sequence caches: GDP recurrent state + conv tail, DSA K/V + indexer K."""

    def __init__(self):
        self.pos = 0
        self.gdp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.idx_k: dict[int, torch.Tensor] = {}


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def topk_stable(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest values along the last axis; ties go to the lower index.

    The indexer score is a sum of ReLUs, so several keys can score exactly 0, and torch.topk breaks such ties
    differently for different tensor sizes. A stable descending sort makes the reference deterministic.
    """
    return torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :k]


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class GgufWeights:
    """--weights-gguf: the quantized tensors of a GGUF made from this checkpoint (llama.cpp names), dequantized with
    gguf-py, in place of the checkpoint's: the experts and every linear stored in a quantized type (Q8_0 qscale linears,
    the K/i-quant experts). F32/F16/BF16 tensors are left to the checkpoint (the same values)."""

    def __init__(self, path: str | pathlib.Path, cfg: "Config"):
        here = pathlib.Path(__file__).resolve().parents[2] / "engine" / "third_party" / "strata-gguf-py"
        sys.path.insert(0, str(here))
        from gguf import GGUFReader, GGMLQuantizationType, quants
        self.quants, self.Q = quants, GGMLQuantizationType
        self.rd = GGUFReader(str(path))
        plain = {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16}
        by_name = {t.name: t for t in self.rd.tensors if t.tensor_type not in plain}
        self.lin: dict[str, object] = {}        # checkpoint prefix (without .weight) -> tensor
        self.exp: dict[tuple[str, str], object] = {}   # (layers.N, w1|w2) -> 3D expert tensor
        self.perm: dict[str, tuple[int, int, int]] = {}  # checkpoint prefix -> (householder, heads, rows per unit)
        for gn, cn in (("output", "output"), ("token_embd", "tok_embeddings")):
            t = by_name.pop(gn + ".weight", None)
            if t is not None:
                self.lin[cn] = t
        for b, blk in enumerate(cfg.blocks):
            ms, fs = f"layers.{blk['mixer_sub']}", f"layers.{blk['ffn_sub']}" if blk.get("ffn_sub") is not None else None
            names = {f"blk.{b}.attn_q": f"{ms}.attention.wq", f"blk.{b}.attn_k": f"{ms}.attention.wk",
                     f"blk.{b}.attn_v": f"{ms}.attention.wv", f"blk.{b}.attn_output": f"{ms}.attention.wo",
                     f"blk.{b}.attn_gate": f"{ms}.attention.wo_gate",
                     f"blk.{b}.ssm_alpha": f"{ms}.attention.w_decay", f"blk.{b}.ssm_beta": f"{ms}.attention.w_beta",
                     f"blk.{b}.indexer.attn_q_b": f"{ms}.attention.indexer.wq_b",
                     f"blk.{b}.indexer.attn_k": f"{ms}.attention.indexer.wk"}
            if blk["mixer"] == "gdp":
                # llama.cpp's converter stores these rows (householder, head, unit); the checkpoint (head, householder)
                for cn, unit in ((f"{ms}.attention.wk", cfg.g_k), (f"{ms}.attention.wv", cfg.g_v),
                                 (f"{ms}.attention.w_beta", 1)):
                    self.perm[cn] = (cfg.g_hh, cfg.g_heads, unit)
            if fs is not None:
                names.update({f"blk.{b}.ffn_up_shexp": f"{fs}.shared_experts.w1",
                              f"blk.{b}.ffn_down_shexp": f"{fs}.shared_experts.w2",
                              f"blk.{b}.ffn_up": f"{fs}.ffn.ffn.w1", f"blk.{b}.ffn_down": f"{fs}.ffn.ffn.w2",
                              f"blk.{b}.ffn_latent_down": f"{fs}.routed_expert_down_proj",
                              f"blk.{b}.ffn_latent_up": f"{fs}.routed_expert_up_proj"})
                for g, w in (("ffn_up_exps", "w1"), ("ffn_down_exps", "w2")):
                    t = by_name.pop(f"blk.{b}.{g}.weight", None)
                    if t is not None:
                        self.exp[(fs, w)] = t
            for gn, cn in names.items():
                t = by_name.pop(gn + ".weight", None)
                if t is not None:
                    self.lin[cn] = t
        self.unmapped = sorted(by_name)

    def _deq(self, data: np.ndarray, qtype) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.quants.dequantize(np.asarray(data), qtype), dtype=np.float32))

    def linear(self, prefix: str) -> torch.Tensor | None:
        """(out, in); GGUFReader pads the data's shape with leading 1s."""
        t = self.lin.get(prefix)
        if t is None:
            return None
        d = np.asarray(t.data)
        w = self._deq(d.reshape(d.shape[-2], d.shape[-1]), t.tensor_type)
        if prefix in self.perm:
            hh, h, unit = self.perm[prefix]
            w = w.reshape(hh, h, unit, -1).transpose(0, 1).reshape(w.shape)
        return w

    def expert(self, layer: str, e: int, w: str) -> torch.Tensor | None:
        """Expert e's (out, in) slice of a (n_expert, out, in) tensor."""
        t = self.exp.get((layer, w))
        if t is None:
            return None
        d = np.asarray(t.data)
        d = d.reshape(-1, d.shape[-2], d.shape[-1])
        return self._deq(d[e], t.tensor_type)


class NemoChonkRef:
    def __init__(self, model_dir: str | pathlib.Path, num: Num, log=print):
        self.dir = pathlib.Path(model_dir)
        self.cfg = Config(json.loads((self.dir / "params.json").read_text()))
        self.st = SafeTensors(self.dir)
        self.num = num
        self.log = log
        self.expert_loads = 0
        self.force: dict[int, dict[int, list[int]]] = {}   # --force-routing: block -> position -> expert ids
        self.gguf: GgufWeights | None = None               # --weights-gguf
        self.act_q8 = False                                # --act-q8

    def set_forced_routing(self, dump_dir: str | pathlib.Path | None) -> None:
        """Compute every MoE with the expert sets of another implementation's dump (its blk.<b>.topk_ids), so that
        per-tap differences are numerics only. The `topk_ids` tap still holds this model's own selection, which
        nc_compare checks against the other's with the router-key error rule. Positions without forced ids use
        the model's own routing (e.g. the greedy decode after the prompt)."""
        self.force = {}
        if dump_dir is None:
            return
        d = TapDump(dump_dir)
        for name in d.names():
            m = re.match(r"blk\.(\d+)\.topk_ids$", name)
            if m:
                v = d.get(name)
                self.force[int(m.group(1))] = {p: v[i].tolist() for i, p in enumerate(d.rows(name))}

    # -- weights
    def w(self, name: str) -> torch.Tensor:
        if self.gguf is not None and name.endswith(".weight"):
            G = self.gguf.linear(name[: -len(".weight")])    # a quantized tensor of --weights-gguf
            if G is not None:
                return G
        return self.st.f32(name)

    def linear(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """x @ W.T for `prefix.weight`, with the qscale E4M3 round trip when `prefix.qscale_weight` exists."""
        G = self.gguf.linear(prefix) if self.gguf is not None else None
        W = G if G is not None else self.w(prefix + ".weight")
        qs = prefix + ".qscale_weight"
        quantized = qs in self.st
        if quantized and self.num.qscale and G is None:   # a GGUF's quantized linear already holds the rounded values
            W = e4m3_roundtrip(W, self.w(qs))
        if quantized and self.num.act_mxfp8:
            x = mxfp8_act(x)
        return self.num.r(x @ W.T)

    # -- wide residual
    def read(self, streams: torch.Tensor, logit_name: str, norm_name: str) -> torch.Tensor:
        """sigmoid(read_logit)-weighted sum of the streams, then RMSNorm * weight. streams: [T, R, dim]."""
        f = self.num.r(torch.sigmoid(self.w(logit_name)))
        mix = self.num.r((streams * f[None, :, None]).sum(1))
        return self.num.r(rms(mix, self.w(norm_name), self.cfg.eps))

    def write(self, streams: torch.Tensor, update: torch.Tensor, prefix: str) -> torch.Tensor:
        """streams * (1 - max_forget * sigmoid(-retention)) + 2 * sigmoid(write) * update."""
        write = 2.0 * torch.sigmoid(self.w(prefix + ".writer.write_logit"))
        keep = 1.0 - self.cfg.max_forget * torch.sigmoid(-self.w(prefix + ".writer.discount.retention_logit"))
        return self.num.r(streams * keep[None, :, None] + update[:, None, :] * write[None, :, None])

    # -- mixers
    def gdp(self, x: torch.Tensor, sub: int, st: State) -> torch.Tensor:
        c = self.cfg
        p = f"layers.{sub}.attention"
        H, K, V, HH = c.g_heads, c.g_k, c.g_v, c.g_hh
        T = x.shape[0]
        q = x @ self.w(p + ".wq.weight").T
        k = x @ self.w(p + ".wk.weight").T
        v = x @ self.w(p + ".wv.weight").T
        gate = self.num.r(x @ self.w(p + ".wo_gate.weight").T)
        qkv = self.num.r(torch.cat((q, k, v), -1))
        conv_w = torch.cat([self.w(f"{p}.{n}_conv1d.weight").reshape(-1, c.g_conv) for n in "qkv"], 0)  # [C, width]
        S, tail = st.gdp.get(sub, (torch.zeros(H, V, K), torch.zeros(c.g_conv - 1, qkv.shape[1])))
        padded = torch.cat((tail, qkv), 0)
        conv = sum(padded[i:i + T] * conv_w[:, i] for i in range(c.g_conv))
        conv = self.num.r(torch.nn.functional.silu(conv))
        new_tail = padded[-(c.g_conv - 1):].clone()
        qd, kd = H * K, H * HH * K
        qh = l2norm(conv[:, :qd].reshape(T, H, K)) * (K ** -0.5)
        kh = l2norm(conv[:, qd:qd + kd].reshape(T, H, HH, K))
        vh = conv[:, qd + kd:].reshape(T, H, HH, V)
        decay = self.num.r(x @ self.w(p + ".w_decay.weight").T)
        beta = torch.sigmoid(self.num.r(x @ self.w(p + ".w_beta.weight").T).reshape(T, H, HH))
        g = -torch.exp(self.w(p + ".decay.A_log")) * torch.nn.functional.softplus(decay + self.w(p + ".decay.dt_bias"))
        if c.g_lower is not None:
            g = g.clamp_min(c.g_lower)
        out = torch.empty(T, H, V)
        S = S.clone()
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(HH):
                kj = kh[t, :, j]                                   # [H, K]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                S = S + (beta[t, :, j, None] * (vh[t, :, j] - pred))[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, qh[t])
        st.gdp[sub] = (S, new_tail)
        y = self.num.r(out) * torch.nn.functional.silu(gate.reshape(T, H, V))
        y = rms(y, None, c.eps).reshape(T, H * V) * self.w(p + ".o_norm.weight")
        return self.linear(self.num.r(y), p + ".wo")

    def dsa(self, x: torch.Tensor, sub: int, blk: dict, st: State, last_topk: list) -> torch.Tensor:
        c = self.cfg
        p = f"layers.{sub}.attention"
        T = x.shape[0]
        q = self.linear(x, p + ".wq").reshape(T, c.n_heads, c.head_dim)
        k = self.linear(x, p + ".wk").reshape(T, c.n_kv_heads, c.head_dim)
        v = self.linear(x, p + ".wv").reshape(T, c.n_kv_heads, c.head_dim)
        K0, V0 = st.kv.get(sub, (torch.zeros(0, c.n_kv_heads, c.head_dim), torch.zeros(0, c.n_kv_heads, c.head_dim)))
        Kc, Vc = torch.cat((K0, k), 0), torch.cat((V0, v), 0)
        st.kv[sub] = (Kc, Vc)
        n_kv = Kc.shape[0]
        qpos = torch.arange(st.pos, st.pos + T)
        allowed = torch.arange(n_kv)[None, :] <= qpos[:, None]          # causal [T, n_kv]
        if blk.get("indexer"):
            iq = self.linear(layernorm(x, self.w(p + ".indexer.q_input_norm.weight"),
                                       self.w(p + ".indexer.q_input_norm.bias"), c.idx_eps), p + ".indexer.wq_b")
            iq = iq.reshape(T, c.idx_heads, c.idx_dim)
            ik = layernorm(self.num.r(x @ self.w(p + ".indexer.wk.weight").T),
                           self.w(p + ".indexer.k_norm.weight"), self.w(p + ".indexer.k_norm.bias"), c.idx_eps)
            ik = self.num.r(ik)
            wts = self.num.r(x @ self.w(p + ".indexer.weights_proj.weight").T) * (c.idx_dim ** -0.5 * c.idx_heads ** -0.5)
            Kidx = torch.cat((st.idx_k.get(sub, torch.zeros(0, c.idx_dim)), ik), 0)
            st.idx_k[sub] = Kidx
            if n_kv > c.idx_topk:
                score = torch.einsum("thd,sd->ths", iq, Kidx).relu()
                score = (score * wts[:, :, None]).sum(1).masked_fill(~allowed, float("-inf"))
                top = topk_stable(score, c.idx_topk)
                sel = torch.zeros_like(allowed)
                sel.scatter_(1, top, True)
                allowed = allowed & sel
            last_topk[:] = [allowed]
        elif blk.get("sparse") and last_topk:
            allowed = allowed & last_topk[0]
        scale = c.head_dim ** -0.5
        g = c.n_heads // c.n_kv_heads
        Kr = Kc.repeat_interleave(g, dim=1)                            # [n_kv, H, D]
        Vr = Vc.repeat_interleave(g, dim=1)
        att = torch.einsum("thd,shd->ths", q, Kr) * scale
        att = att.masked_fill(~allowed[:, None, :], float("-inf")).softmax(-1)
        o = self.num.r(torch.einsum("ths,shd->thd", att, Vr)).reshape(T, c.n_heads * c.head_dim)
        return self.linear(o, p + ".wo")

    # -- FFNs
    def relu2(self, x: torch.Tensor, routed: bool) -> torch.Tensor:
        cl = self.cfg.clamp * torch.tanh(x / self.cfg.clamp)
        if routed:
            cl = self.num.r(cl)        # moe.py clamped_relu2: the clamp is rounded to BF16 before squaring
        return self.num.r(torch.relu(cl).square())

    def dense(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        return self.linear(self.relu2(self.linear(x, prefix + ".w1"), routed=False), prefix + ".w2")

    def moe(self, sc: torch.Tensor, ffn_in: torch.Tensor, sub: int, taps: dict, forced: torch.Tensor | None = None):
        c = self.cfg
        p = f"layers.{sub}"
        logits = sc @ self.w(p + ".gate.weight").T                     # fp32 (GateLinear force_fp32_compute)
        scores = torch.sigmoid(logits)
        bias = self.w(p + ".router_biases") if (p + ".router_biases") in self.st else None
        keys = scores if bias is None else (logits + bias if c.bias_space == "logit" else scores + bias)
        own = topk_stable(keys, c.topk)
        ids = forced if forced is not None else own
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * c.routed_scale
        latent = self.linear(sc, p + ".routed_expert_down_proj")        # [T, latent]
        acc = torch.zeros(sc.shape[0], c.latent)
        for e in torch.unique(ids).tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            w1 = self.gguf.expert(p, e, "w1") if self.gguf is not None else None
            w2 = self.gguf.expert(p, e, "w2") if self.gguf is not None else None
            if w1 is None:
                w1 = dequant_mxfp4(self.st.u8(f"{p}.experts.{e}.w1.weight"), self.st.u8(f"{p}.experts.{e}.w1.weight_scale"))
            if w2 is None:
                w2 = dequant_mxfp4(self.st.u8(f"{p}.experts.{e}.w2.weight"), self.st.u8(f"{p}.experts.{e}.w2.weight_scale"))
            self.expert_loads += 1
            xin = latent[rows]
            if self.act_q8 and self.gguf is not None and (p, "w1") in self.gguf.exp:
                xin = act_q8_1(xin)
            h = self.relu2(self.num.r(xin @ w1.T), routed=True)
            if self.act_q8 and self.gguf is not None and (p, "w2") in self.gguf.exp:
                h = act_q8_1(h)
            acc.index_add_(0, rows, self.num.r(h @ w2.T) * wts[rows, slot, None])
        routed = rms(self.num.r(acc), self.w(p + ".routed_expert_norm.weight"), c.eps)
        routed = self.linear(self.num.r(routed), p + ".routed_expert_up_proj")
        shared = self.dense(ffn_in, p + ".shared_experts")
        taps.update(router_logits=logits, router_keys=keys, topk_ids=own, topk_w=wts, routed_out=routed, shared_out=shared)
        return routed + shared

    # -- forward
    def forward(self, tokens: list[int], st: State, tw: TapWriter | None = None) -> torch.Tensor:
        """Run `tokens` from position st.pos. Returns fp32 logits [T, V]; writes taps to `tw` if given."""
        c = self.cfg
        T = len(tokens)
        positions = list(range(st.pos, st.pos + T))

        def tap(name, value):
            if tw is not None:
                tw.put(name, value.numpy() if isinstance(value, torch.Tensor) else value, positions)

        emb = self.w("tok_embeddings.weight")[torch.tensor(tokens)]
        tap("embd", emb)
        streams = emb[:, None, :].repeat(1, c.R, 1)
        last_topk: list = []
        for b, blk in enumerate(c.blocks):
            t0 = time.time()
            ms, fs = blk["mixer_sub"], blk["ffn_sub"]
            sc = None
            if blk["ffn"] == "moe":
                sc = self.read(streams, f"layers.{fs}.shortcut_moe_reader.read_logit", f"layers.{fs}.shortcut_moe_pre_norm.weight")
                tap(f"blk.{b}.moe_in", sc)
            x = self.read(streams, f"layers.{ms}.attention_connection.reader.read_logit", f"layers.{ms}.attention_norm.weight")
            tap(f"blk.{b}.attn_in", x)
            mix = self.gdp(x, ms, st) if blk["mixer"] == "gdp" else self.dsa(x, ms, blk, st, last_topk)
            tap(f"blk.{b}.mixer_out", mix)
            streams = self.write(streams, mix, f"layers.{ms}.attention_connection")
            if blk["ffn"] is not None:
                tap(f"blk.{b}.mixer_streams", streams)
                f_in = self.read(streams, f"layers.{fs}.ffn_connection.reader.read_logit", f"layers.{fs}.ffn_norm.weight")
                tap(f"blk.{b}.ffn_in", f_in)
                if blk["ffn"] == "dense":
                    out = self.dense(f_in, f"layers.{fs}.ffn.ffn")
                else:
                    mt: dict = {}
                    fmap = self.force.get(b)
                    forced = None
                    if fmap and all(p in fmap for p in positions):
                        forced = torch.tensor([fmap[p] for p in positions], dtype=torch.long)
                    out = self.moe(sc, f_in, fs, mt, forced)
                    for k2, v2 in mt.items():
                        tap(f"blk.{b}.{k2}", v2)
                tap(f"blk.{b}.ffn_out", out)
                streams = self.write(streams, out, f"layers.{fs}.ffn_connection")
            tap(f"blk.{b}.streams", streams)
            self.log(f"[ref] block {b:2d} {blk['mixer']}{'+' + blk['ffn'] if blk['ffn'] else ''} T={T} {time.time() - t0:.1f}s")
        h = self.read(streams, "wide_residual_readout.read_logit", "norm.weight")
        tap("final_h", h)
        logits = h @ self.w("output.weight").T
        if not c.logits_fp32:
            logits = self.num.r(logits)
        st.pos += T
        return logits


# ----------------------------------------------------------------------------------------------- CLI


SCORE_TOPK = 64


def score_rows(logits: torch.Tensor, tokens: list[int], first_line: int, f) -> int:
    """Per prompt position p < T-1: the next token's log-probability and the 64 most likely tokens, in
    terminal/tools/quant_quality.py's RUN.tsv format (what strata-nemochonk --score writes). Returns the line count."""
    lp = torch.log_softmax(logits.double(), dim=-1)
    n = 0
    for pos in range(len(tokens) - 1):
        row, tgt = lp[pos], tokens[pos + 1]
        top = torch.topk(row, SCORE_TOPK)
        am = int(top.indices[0])
        f.write(f"{pos}\t{tgt}\t{float(row[tgt]):.6f}\t{am}\t{float(top.values[0]):.6f}\t{int(am == tgt)}\t"
                f"{float(row[2]):.6f}\t{float(row[tgt]):.6f}\t" +
                "\t".join(f"{int(i)}:{float(v):.6f}" for i, v in zip(top.indices, top.values)) + "\n")
        n += 1
    return n


def run_prompt(model: NemoChonkRef, tokens: list[int], out: pathlib.Path | None, gen: int, tap_rows: str, meta: dict,
               score=None):
    T = len(tokens)
    if tap_rows == "all":
        rows = None
    else:
        n = int(tap_rows.split(":")[1])
        rows = list(range(max(0, T - n), T))
    tw = TapWriter(out, rows=rows, meta=meta) if out is not None else None
    st = State()
    logits = model.forward(tokens, st, tw)
    if score is not None:
        f, segs, name = score
        first = segs[-1]["end_line"] if segs else 0
        segs.append({"name": name, "first_line": first, "end_line": first + score_rows(logits, tokens, first, f)})
    if tw is not None:
        tw.put("logits", logits[-1:].numpy(), [T - 1], rows=[T - 1])
    generated, gaps = [], []

    def pick(row: torch.Tensor) -> int:
        top2 = torch.topk(row.float(), 2).values
        gaps.append(float(top2[0] - top2[1]))      # greedy_gap: how near a tie this greedy step was
        return int(row.argmax())

    nxt = pick(logits[-1])
    for _ in range(gen):
        generated.append(nxt)
        if len(generated) == gen:
            break
        nxt = pick(model.forward([nxt], st)[-1])
    if tw is not None:
        tw.put("tokens", np.array(tokens, dtype=np.int32), list(range(T)), rows=list(range(T)))
        if generated:
            gpos = list(range(T, T + len(generated)))
            tw.put("greedy", np.array(generated, dtype=np.int32), gpos, rows=gpos)
            tw.put("greedy_gap", np.array(gaps[: len(generated)], dtype=np.float32), gpos, rows=gpos)
        tw.close()
    return logits[-1], generated


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="folder with params.json + consolidated*.safetensors")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokens", help="comma-separated token ids")
    src.add_argument("--prompts", help='JSON list of {"name": ..., "tokens": [...]}')
    ap.add_argument("--out", help="tap dump folder (one subfolder per prompt with --prompts)")
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate after the prompt")
    ap.add_argument("--tap-rows", default="all", help="'all' or 'last:N' (rows kept in hidden-state taps)")
    ap.add_argument("--rounding", choices=("fp32", "serve"), default="fp32")
    ap.add_argument("--no-qscale", action="store_true", help="keep raw BF16 for the qscale_weight linears")
    ap.add_argument("--act-mxfp8", action="store_true", help="MXFP8 activations into the qscale linears")
    ap.add_argument("--force-routing", metavar="DUMP",
                    help="use the expert sets of another dump (blk.<b>.topk_ids; with --prompts: one subfolder per prompt)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--act-q8", action="store_true", help="with --weights-gguf: BF16 + Q8_1 activations into the GGUF's "
                    "quantized experts, as the engine's K/i-quant kernels do")
    ap.add_argument("--weights-gguf", metavar="GGUF", help="take the quantized tensors (experts, Q8_0 linears) from this "
                    "GGUF of the same checkpoint (CLAUDE.md rule 5: the reference on the engine's quantized weights)")
    ap.add_argument("--score-out", metavar="TSV", help="per prompt position: log-prob of the next token and the top 64, "
                    "as strata-nemochonk --score writes them (+ TSV.seg.json; one segment per prompt)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    num = Num(a.rounding, qscale=not a.no_qscale, act_mxfp8=a.act_mxfp8)
    log = (lambda *_: None) if a.quiet else (lambda s: print(s, file=sys.stderr, flush=True))
    model = NemoChonkRef(a.model, num, log=log)
    if a.weights_gguf:
        model.gguf = GgufWeights(a.weights_gguf, model.cfg)
        model.act_q8 = a.act_q8
        log(f"[ref] {a.weights_gguf}: {len(model.gguf.lin)} linears, {len(model.gguf.exp)} expert tensors from the GGUF")
        if model.gguf.unmapped:
            raise SystemExit(f"quantized GGUF tensors with no checkpoint name: {model.gguf.unmapped[:8]}")
    if a.tokens:
        prompts = [{"name": "p0", "tokens": [int(t) for t in a.tokens.split(",")]}]
    else:
        prompts = json.loads(pathlib.Path(a.prompts).read_text())
    params_sha = hashlib.sha256((pathlib.Path(a.model) / "params.json").read_bytes()).hexdigest()[:12]
    score_f = open(a.score_out, "w") if a.score_out else None
    segs: list[dict] = []
    for pr in prompts:
        out = None
        if a.out:
            out = pathlib.Path(a.out) / pr["name"] if a.prompts else pathlib.Path(a.out)
        forced_dir = None
        if a.force_routing:
            forced_dir = pathlib.Path(a.force_routing) / pr["name"] if a.prompts else pathlib.Path(a.force_routing)
        model.set_forced_routing(forced_dir)
        meta = {"impl": "nemochonk_ref", "model": str(a.model), "params_sha256_12": params_sha, "tokens": pr["tokens"],
                "rounding": a.rounding, "qscale": not a.no_qscale, "act_mxfp8": a.act_mxfp8,
                "forced_routing": str(forced_dir) if forced_dir else None, "weights_gguf": a.weights_gguf, "act_q8": a.act_q8}
        t0 = time.time()
        last, gen = run_prompt(model, pr["tokens"], out, a.gen, a.tap_rows, meta,
                               score=(score_f, segs, pr["name"]) if score_f else None)
        if score_f:
            score_f.flush()
            pathlib.Path(a.score_out + ".seg.json").write_text(json.dumps({"segments": segs}))
        top = torch.topk(last, 5)
        print(json.dumps({"name": pr["name"], "n_tokens": len(pr["tokens"]), "top5": top.indices.tolist(),
                          "top5_logits": [round(v, 4) for v in top.values.tolist()], "greedy": gen,
                          "seconds": round(time.time() - t0, 1), "expert_loads": model.expert_loads}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
