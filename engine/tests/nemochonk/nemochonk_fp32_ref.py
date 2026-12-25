"""nemochonk_fp32_ref.py - fp32 CPU reference for Mistral 5 NemoChonk (Nano-95B-A7B), for terminal/tools/nc_golden.py.

It runs the real checkpoint. nemochonk_pyref.py beside it is something else: a tiny made-up model for the unit tests.

Written from Mistral's vLLM model code (github.com/mistral/Mistral5-NemoChonk-Preview @ 16916ca8d,
vllm/models/mistral/mistral_large5/nvidia: model.py, wide_residual.py, gdp.py, gdp_log_decay.py, moe.py, mlp.py,
sparse_mqa.py, indexer.py; vllm/models/mistral/common/layer_pattern.py; vllm/transformers_utils/configs/mistral.py),
not from the Strata engine. It reads the consolidated safetensors + params.json directly (no `safetensors`
package) and loads weights lazily: one tensor at a time, routed experts only when a token selects them.

    python engine/tests/nemochonk/nemochonk_fp32_ref.py --model DIR --ids set.nc.ids.json --out REF.tsv

Per position it writes the next token's log-probability and the 64 most likely tokens, in terminal/tools/quant_quality.py's
RUN.tsv format (+ REF.tsv.seg.json).

Numerics:

* `--rounding fp32` (default): every activation stays fp32; weights are the stored BF16 values.
* `--rounding serve`: BF16 at the points where vLLM rounds (BF16 streams, linear outputs, norm outputs, the
  routed experts' clamp). Compared with fp32, it shows how much of an engine's difference is plain BF16 rounding.
* The 104 `qscale_weight` linears are E4M3-rounded with their 1x32 block scales, as `quantize_weight_to_mxfp8`
  does at load in Mistral's serving path. `--no-qscale` keeps raw BF16.
* Not emulated: MXFP8 activations, the fp8 DSA KV cache and the fp8 indexer (all on in params.json).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
import time

import numpy as np
import torch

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
    """Rounding policy (fp32 or vLLM's BF16 points) and the qscale switch."""

    def __init__(self, rounding: str, qscale: bool):
        self.serve = rounding == "serve"
        self.qscale = qscale

    def r(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.bfloat16).float() if self.serve else x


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


class NemoChonkRef:
    def __init__(self, model_dir: str | pathlib.Path, num: Num):
        self.dir = pathlib.Path(model_dir)
        self.cfg = Config(json.loads((self.dir / "params.json").read_text()))
        self.st = SafeTensors(self.dir)
        self.num = num

    # -- weights
    def w(self, name: str) -> torch.Tensor:
        return self.st.f32(name)

    def linear(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        """x @ W.T for `prefix.weight`, with the qscale E4M3 round trip when `prefix.qscale_weight` exists."""
        W = self.w(prefix + ".weight")
        qs = prefix + ".qscale_weight"
        if self.num.qscale and qs in self.st:
            W = e4m3_roundtrip(W, self.w(qs))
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
    def gdp(self, x: torch.Tensor, sub: int) -> torch.Tensor:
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
        padded = torch.cat((torch.zeros(c.g_conv - 1, qkv.shape[1]), qkv), 0)
        conv = sum(padded[i:i + T] * conv_w[:, i] for i in range(c.g_conv))
        conv = self.num.r(torch.nn.functional.silu(conv))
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
        S = torch.zeros(H, V, K)
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(HH):
                kj = kh[t, :, j]                                   # [H, K]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                S = S + (beta[t, :, j, None] * (vh[t, :, j] - pred))[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, qh[t])
        y = self.num.r(out) * torch.nn.functional.silu(gate.reshape(T, H, V))
        y = rms(y, None, c.eps).reshape(T, H * V) * self.w(p + ".o_norm.weight")
        return self.linear(self.num.r(y), p + ".wo")

    def dsa(self, x: torch.Tensor, sub: int, blk: dict, last_topk: list) -> torch.Tensor:
        c = self.cfg
        p = f"layers.{sub}.attention"
        T = x.shape[0]
        q = self.linear(x, p + ".wq").reshape(T, c.n_heads, c.head_dim)
        k = self.linear(x, p + ".wk").reshape(T, c.n_kv_heads, c.head_dim)
        v = self.linear(x, p + ".wv").reshape(T, c.n_kv_heads, c.head_dim)
        pos = torch.arange(T)
        allowed = pos[None, :] <= pos[:, None]                          # causal [T, T]
        if blk.get("indexer"):
            iq = self.linear(layernorm(x, self.w(p + ".indexer.q_input_norm.weight"),
                                       self.w(p + ".indexer.q_input_norm.bias"), c.idx_eps), p + ".indexer.wq_b")
            iq = iq.reshape(T, c.idx_heads, c.idx_dim)
            ik = layernorm(self.num.r(x @ self.w(p + ".indexer.wk.weight").T),
                           self.w(p + ".indexer.k_norm.weight"), self.w(p + ".indexer.k_norm.bias"), c.idx_eps)
            ik = self.num.r(ik)
            wts = self.num.r(x @ self.w(p + ".indexer.weights_proj.weight").T) * (c.idx_dim ** -0.5 * c.idx_heads ** -0.5)
            if T > c.idx_topk:
                score = torch.einsum("thd,sd->ths", iq, ik).relu()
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
        Kr = k.repeat_interleave(g, dim=1)                             # [T, H, D]
        Vr = v.repeat_interleave(g, dim=1)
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

    def moe(self, sc: torch.Tensor, ffn_in: torch.Tensor, sub: int) -> torch.Tensor:
        c = self.cfg
        p = f"layers.{sub}"
        logits = sc @ self.w(p + ".gate.weight").T                     # fp32 (GateLinear force_fp32_compute)
        scores = torch.sigmoid(logits)
        bias = self.w(p + ".router_biases") if (p + ".router_biases") in self.st else None
        keys = scores if bias is None else (logits + bias if c.bias_space == "logit" else scores + bias)
        ids = topk_stable(keys, c.topk)
        wts = scores.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * c.routed_scale
        latent = self.linear(sc, p + ".routed_expert_down_proj")        # [T, latent]
        acc = torch.zeros(sc.shape[0], c.latent)
        for e in torch.unique(ids).tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            w1 = dequant_mxfp4(self.st.u8(f"{p}.experts.{e}.w1.weight"), self.st.u8(f"{p}.experts.{e}.w1.weight_scale"))
            w2 = dequant_mxfp4(self.st.u8(f"{p}.experts.{e}.w2.weight"), self.st.u8(f"{p}.experts.{e}.w2.weight_scale"))
            h = self.relu2(self.num.r(latent[rows] @ w1.T), routed=True)
            acc.index_add_(0, rows, self.num.r(h @ w2.T) * wts[rows, slot, None])
        routed = rms(self.num.r(acc), self.w(p + ".routed_expert_norm.weight"), c.eps)
        routed = self.linear(self.num.r(routed), p + ".routed_expert_up_proj")
        return routed + self.dense(ffn_in, p + ".shared_experts")

    # -- forward
    def forward(self, tokens: list[int]) -> torch.Tensor:
        """fp32 logits [T, V] of the prompt `tokens`."""
        c = self.cfg
        T = len(tokens)
        emb = self.w("tok_embeddings.weight")[torch.tensor(tokens)]
        streams = emb[:, None, :].repeat(1, c.R, 1)
        last_topk: list = []
        for b, blk in enumerate(c.blocks):
            t0 = time.time()
            ms, fs = blk["mixer_sub"], blk["ffn_sub"]
            if blk["ffn"] == "moe":        # read before the mixer writes
                sc = self.read(streams, f"layers.{fs}.shortcut_moe_reader.read_logit", f"layers.{fs}.shortcut_moe_pre_norm.weight")
            x = self.read(streams, f"layers.{ms}.attention_connection.reader.read_logit", f"layers.{ms}.attention_norm.weight")
            mix = self.gdp(x, ms) if blk["mixer"] == "gdp" else self.dsa(x, ms, blk, last_topk)
            streams = self.write(streams, mix, f"layers.{ms}.attention_connection")
            if blk["ffn"] is not None:
                f_in = self.read(streams, f"layers.{fs}.ffn_connection.reader.read_logit", f"layers.{fs}.ffn_norm.weight")
                out = self.dense(f_in, f"layers.{fs}.ffn.ffn") if blk["ffn"] == "dense" else self.moe(sc, f_in, fs)
                streams = self.write(streams, out, f"layers.{fs}.ffn_connection")
            print(f"[ref] block {b:2d} {blk['mixer']}{'+' + blk['ffn'] if blk['ffn'] else ''} T={T} {time.time() - t0:.1f}s",
                  file=sys.stderr, flush=True)
        h = self.read(streams, "wide_residual_readout.read_logit", "norm.weight")
        logits = h @ self.w("output.weight").T
        return logits if c.logits_fp32 else self.num.r(logits)


# ----------------------------------------------------------------------------------------------- CLI


SCORE_TOPK = 64
EOS = 2


def score_rows(logits: torch.Tensor, tokens: list[int], f) -> int:
    """Per prompt position p < T-1: the next token's log-probability and the 64 most likely tokens, in
    terminal/tools/quant_quality.py's RUN.tsv format. Returns the line count."""
    lp = torch.log_softmax(logits.double(), dim=-1)
    n = 0
    for pos in range(len(tokens) - 1):
        row, tgt = lp[pos], tokens[pos + 1]
        top = torch.topk(row, SCORE_TOPK)
        am = int(top.indices[0])
        lt, le = float(row[tgt]), float(row[EOS])
        lt_ne = lt if tgt == EOS else lt - math.log1p(-min(math.exp(le), 1 - 1e-15))   # with </s> left out
        f.write(f"{pos}\t{tgt}\t{lt:.6f}\t{am}\t{float(top.values[0]):.6f}\t{int(am == tgt)}\t"
                f"{le:.6f}\t{lt_ne:.6f}\t" +
                "\t".join(f"{int(i)}:{float(v):.6f}" for i, v in zip(top.indices, top.values)) + "\n")
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="folder with params.json + consolidated*.safetensors")
    ap.add_argument("--ids", required=True, help="the set from `nc_golden.py ids`")
    ap.add_argument("--out", required=True, metavar="TSV")
    ap.add_argument("--rounding", choices=("fp32", "serve"), default="fp32")
    ap.add_argument("--no-qscale", action="store_true", help="keep raw BF16 for the qscale_weight linears")
    a = ap.parse_args(argv)
    model = NemoChonkRef(a.model, Num(a.rounding, qscale=not a.no_qscale))
    segs, line = [], 0
    with open(a.out, "w") as f:
        for s in json.loads(pathlib.Path(a.ids).read_text())["segments"]:
            n = score_rows(model.forward(s["ids"]), s["ids"], f)
            segs.append({"name": s["name"], "first_line": line, "end_line": line + n})
            line += n
    pathlib.Path(a.out + ".seg.json").write_text(json.dumps({"segments": segs}))
    print(f"{a.out}: {line} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
