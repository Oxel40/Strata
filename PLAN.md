# PLAN: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on this fork

Goal: run Nano well on this machine (RX 7800 XT 16 GB gfx1101, 64 GB RAM, Ryzen 7 7700X, SATA SSD; see CLAUDE.md).
The dense part stays in VRAM. The routed experts are a GSQ-RCO-style quant at about the bit rate of the shipped
Qwen3.8-Flash-Next build, split between VRAM and RAM.

Status: plan reviewed 2026-12-18 (decisions in §4). M0 done on 2026-12-18 (§3). Next: M1. §1 was read from code, issues and model files on
2026-12-18. The only things built or run on this machine so far are the M0 results; no model has run yet.

---

## 1. Findings

### 1.1 The model (from `mistralai/NemoChonk-Nano-95B-A7B-Preview`, `params.json`, sha `734979ee`)

- 72 sublayers, pattern `M-M-M*EMEMEM*E…EMEM-M-`, grouped into 40 blocks: 32 GDP mixers (`M`), 8 DSA attention mixers
  (`*`), 28 MoE FFNs (`E`) and 4 dense FFNs (`-`, hidden 12288). dim 3072, vocab 262144, untied head, logits in fp32.
- MoE: 512 experts, top-10, 1 shared expert, sigmoid routing with `NORMALIZED_SIGMOID`, bias in score space,
  `routed_scale` 3.16. **Latent experts**: the routed input goes 3072 -> 768 (`latent_down`), experts are
  768 -> 4096 -> 768 (no gate, squared ReLU with a tanh clamp at 16), then RMSNorm and 768 -> 3072 (`latent_up`).
  The experts were trained with MXFP4 fake quantization (`experts_fake_quant: mxfp4`), so the MXFP4 values are the
  real weights.
- Routed experts: 28 x 512 x 2 x 768 x 4096 = **90.19 B parameters, 47.9 GB in MXFP4**. Everything else is 4.98 B
  (embedding 0.81 B, head 0.81 B, GDP projections 1.96 B, shared experts 0.70 B, dense FFNs 0.30 B, DSA 0.23 B,
  router and latent projections 0.18 B). These are my sums from the shapes. They add up to the stated 95.2 B.
- GDP = Gated Delta Product: 24 heads, qk 128, v 64, 3 Householder updates per token, conv kernel 4.
- DSA attention: 16 query heads, 1 KV head, head_dim 256, no RoPE. Lightning indexer: 4 heads x 128, top-2048.
  `fp8_kv_cache` and `fp8_indexer` are on for the main model.
- MTP: 1 layer (attention + MoE), depth 3 in `params.json`.
- Files: official 63.3 GB in 4 safetensors shards. `ggml-org/...-GGUF` has `MXFP4.gguf` (59.9 GB), `IQ2_M.gguf`
  (37.0 GB) and an mmproj (3.4 GB).

### 1.2 How this engine adds a model family

Every recent family is its own **standalone engine** under `engine/src/<family>/`, with its own binary. None of them
go through the Qwen engine's `core/`, `prefill/` and `program/` code. Ling-3.2-Air (`engine/src/ling32`) is the
closest template, and #10138 follows the same pattern for NemoChonk.

| Piece | Ling32 (in this repo) | NemoChonk (#10138, `engine/src/nemochonk`) |
|---|---|---|
| Build switch | `option(STRATA_BUILD_LING32)` + `add_subdirectory` in `engine/CMakeLists.txt`; own `CMakeLists.txt`, `LING32_CUDA` / `LING32_HIP` | `STRATA_BUILD_NEMOCHONK` in `engine/CMakeLists.txt`; `NEMOCHONK_HIP` comes from #10173 |
| Config | `.strata` file sections, `ling32_model.hpp` | `nc_config.hpp`: reads `params.json` / GGUF keys, maps 72 sublayers to 40 `BlockSpec`s |
| Weight loading | `ling32_file.cpp`, `ling32_model.cu` (one arena, kernel-friendly repacking at load) | `nc_safetensors.hpp`, `nc_gguf.hpp` (19 GGUF types + MXFP4 / FP8-B32 / BF16) |
| Router | `ling32_layers.cu` (ALF-LB router, also the lookahead ranking) | `nc_kernels.cu` (NORMALIZED_SIGMOID top-10) |
| Mixers | KDA + absorbed MLA (`ling32_layers.cu`, `ling32_mla_exp*.cu`) | GDP + DSA MQA with indexer (`nc_kernels.cu`, `nc_engine.cu`) |
| Expert cache | `ling32_tier_store.*`: hot VRAM prefix, pinned-RAM warm tier, LRU VRAM slots, SSD ring, lookahead prefetch | pinned-ring LRU promotion, `--expert-profile`, cold experts on the CPU pool (`nc_cpu_mxfp4.cpp`) |
| CPU experts | `ling32_cpu_expert.*` (bit-identical to the GPU row dot) | `nc_cpu_mxfp4*.cpp`: MXFP4 AVX2; K-quants and IQ types **scalar** |
| Speculative | `ling32_spec.*` (MTP sidecar, GPU accept, KDA rollback) | `--mtp`, GDP rollback history, `--lookup` |
| AMD | the same `.cu` files built as HIP through `engine/include/strata/hip_compat` (force-included), `STRATA_USE_HIP`, `STRATA_WMMA_GFX11` | the same approach in #10173 (it also edits 3 `hip_compat` headers) |
| Terminal | `strata_control/ling32_family.py` (files, flags), `ling32_fit.py` (VRAM/RAM plan), `serve/ling32_kind.py` (engine args), `serve/ling32_dialect.py` (template, tool calls), parser in `serve/frontend.py`, `shape_engine.py` (`--version` identity), `setup.py` menu, `strata_cli/launch/{adopt,catalog,runner,cmd}.py`, `data/ling32-sources.json` (pinned files) | `nemochonk_family.py`, `nemochonk_fit.py`, `serve/nemochonk_kind.py`, `serve/nemochonk_dialect.py`, edits to `frontend.py`, `server.py`, `setup.py`, `shape_engine.py` |

The Qwen engine's expert cache (`engine/src/core/expert_cache.cpp`: STRP profile files, `--expert-profile`,
adaptive swaps, `--resident-budget-gib`) is the most developed placement code in the repo. It is a design reference
for M4, not something NemoChonk can link to.

### 1.3 Issue #10138: yes, build on it

[#10138](https://github.com/Niko1221/Strata/pull/10138) is an open pull request (not merged), ready for review,
mergeable, 80 commits, +26,373 lines, head `baf8bbfc0` (RubenTorney:feat/nemochonk-nano-95b). It is a complete
"zero-GGML" Nano engine: safetensors and GGUF loading, GDP, DSA, latent MoE, MTP, vision, an HTTP server, and Strata
`--serve` / TUI wiring.

Why build on it:
- Its numerics were checked independently. lij768423 compared it against an fp32 reference written from Mistral's
  vLLM code and found 3 bugs: the Tekken pre-tokenizer, the missing E4M3 round trip of `qscale_weight` linears, and
  double rounding in the shared/dense squared ReLU. After the fixes (now merged in the PR) they measured last-position
  KL 7.5e-5, per-layer cosine >= 0.99988, and identical greedy output, on an RTX 4090. These are their numbers, not
  re-measured here.
- It already loads IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS GGUF experts, which is what a GSQ-RCO-style
  quant produces.
- It already splits experts between VRAM and the CPU and has `--expert-profile`.

Caveats:
- **CUDA only in-tree.** The HIP build is a separate PR,
  [#10173](https://github.com/Niko1221/Strata/pull/10173) (carrotciallo, one commit `ea5170824`, +76/−9, based on
  the older `5533f9c67`). It was tested on gfx1100 only: build, unit tests and speed. It did not test output quality,
  gfx1101, or the main engine's HIP build with its `hip_compat` changes.
- **CPU expert kernels for i-quants are scalar.** The AVX2 file covers MXFP4 only. With roughly 75–80 % of experts
  in RAM here, this is probably the decode bottleneck for an IQ quant (unconfirmed static analysis).
- It is large and still changing (zacharyblasczyk's review listed about 10 issues, reported fixed in `65af56093`).
  Pin SHAs and rebase on purpose, not by accident.
- Other code to look at, not inspected yet: mw00/project-maya#1827 (an RDNA3 engine, mentioned in #10114), finty1k0's
  SM75 fork, randomchaos7800-hub's sm_61 branch.

### 1.4 Issue #10176: no conflict now

[#10176](https://github.com/Niko1221/Strata/issues/10176) is a scope proposal with no maintainer reply (0 comments).
It refactors the **Qwen engine**: typed policy headers under `engine/include/strata/{execution,memory,operations,scheduler}`,
`engine/src/backends/cuda/`, and gradual changes to `generate.cpp` / `prefill.cpp` / `verify.cpp`. Its PRs
(#10180, #10183–#10185, #10188, #10189, #10192, #10193, consolidated #10198) are all drafts.

- File overlap with #10138 + #10173: only `engine/CMakeLists.txt` (each adds an option block, a trivial merge). #10198
  (186 files) does not touch `engine/src/nemochonk`, `hip_compat`, `terminal/serve/{server,frontend}.py`,
  `setup.py` or `shape_engine.py`. It does touch `terminal/data/settings-register.json`, which we only change if
  we register new switches.
- Later risk: its north-star layout names `models/nemochonk/` and backend providers for HIP. If that lands, the
  standalone NemoChonk engine might be asked to move behind those seams. That is not in any open PR, so it does
  not block this work. Keep NemoChonk changes inside `engine/src/nemochonk` and the Terminal files above.

### 1.5 llama.cpp as a correctness reference

[#35028](https://github.com/ggml-org/llama.cpp/pull/35028) was merged on 2026-12-17 (`80ca635e1`):
`src/models/nemochonk.cpp` (403 lines), `conversion/nemochonk.py`. [#35025](https://github.com/ggml-org/llama.cpp/pull/35025)
is open and adds in-place GDP replay for rejected MTP drafts. The points below are where an implementation can go
wrong. Each one becomes a test or a tap check:

1. **Wide residual, 3 streams.** Read = `sigmoid(read_logit)`-weighted sum of the streams, then RMSNorm. Write:
   `streams = diag(1 − 0.1·sigmoid(−retention_logit)) · streams + 2·sigmoid(write_logit) ⊗ update`. The final
   hidden state is a read with `hc_head_read` + `output_norm`. (llama.cpp applies the sigmoids at conversion time.)
2. **Shortcut MoE.** The routed input is read with `hc_moe_read` + `ffn_pre_exp_norm` from the streams *before* the
   mixer of the same block. The router and `latent_down` take that input. The shared expert takes the normal FFN read
   after the mixer. Output = shared + `latent_up(RMSNorm(Σ w·expert(latent)))`.
3. **Router.** Sigmoid probabilities. In score space, the bias is added to the probabilities for selection only, and
   the weights use the unbiased probabilities, normalized, × 3.16. (`router_bias_space: logit` is the Flash variant.)
4. **Clamped ReLU²** = `relu(16·tanh(x/16))²`. The routed experts round the clamp to BF16 first. The shared/dense FFN
   computes in fp32 with a single rounding (lij's fix 3).
5. **GDP.** q, k, v are concatenated, k and v reordered so that each update's heads are contiguous, then causal conv
   (k=4) + SiLU. L2-normalize q and k (eps 1e-6). `beta = sigmoid`, `g = softplus(alpha + dt_bias)·(−exp(A_log))`.
   Per token, 3 updates: the decay applies on the first update only, the read (q) on the last only. v is padded 64
   -> 128. Output: `silu(wg·x)` gate, per-head RMSNorm × `ssm_norm`, then `wo`.
6. **DSA.** MQA without RoPE, scale 1/16. Indexer: LayerNorm with bias on the q input and on k; head weights scaled by
   1/sqrt(128·4); top-2048. It is only active when the KV is longer than 2048, so test above 2048 tokens.
7. **`qscale_weight` linears** (MQA, indexer q_b, dense, shared expert, MTP: 104 tensors) are E4M3-rounded at load in
   Mistral's serving path. llama.cpp's converter *drops* the scale for BF16 weights. Decide which one the reference
   follows, and use the same choice in the engine.
8. **MTP head**: `eh_proj([enorm(e); hnorm(h)])`, then an attention layer (its own DSA config, `fp8_kv_cache: false`),
   then a MoE with the shortcut from `ffn_pre_exp_norm(x)`, then `shared_head_norm`, then the shared output head.
   Rollback after a rejected draft is 3 state updates per token (#35025).

The original source is Mistral's vLLM model code (`vllm/models/mistral/mistral_large5`, per lij768423). It needs
Hopper/Blackwell, so here we read it as the spec. We do not run it.

### 1.6 The quant target

Expert bit rates of the shipped ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO builds (`terminal/data/gguf_fingerprints.json`):

| Build | Experts bpw | Nano's experts at that rate |
|---|---:|---:|
| Q2_0 | 2.25 | 25.4 GB |
| IQ2_XS | 2.35 | 26.5 GB |
| IQ3_XXS | 2.84 | 32.0 GB |
| IQ3_S (setup recommends it for 64 GB PCs) | 3.33 | 37.6 GB |

**Budget: 3.3 bpw for the experts (about 37.6 GB)**, the same as IQ3_S (decided 2026-12-18).

No Nano GSQ-RCO quant exists (Hugging Face search on 2026-12-18: nothing from ISTA-DASLab). I do not know whether
ISTA's tools are public. So the quant here is *GSQ-RCO-style*, and it must not be labelled as ISTA-DASLab's:
- "GSQ" part: each tensor is rounded to a low-bit GGUF type (IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS), with an importance
  matrix from calibration activations.
- "RCO" part: a type is chosen per tensor, separately for each layer's up and down experts, under the total budget,
  by measured sensitivity (output KL against the reference when that one tensor group is quantized).
- The source for the experts is the MXFP4 weights (exact). The dense part is not re-quantized below 8 bits (see 1.7).

### 1.7 Fit estimate (arithmetic; measured against in M1)

The table is the budget: experts at 3.3 bpw (milestone Q). M1 checked it with a 3.29 bpw fit-test GGUF (§4 item 6,
results under M1). The second table is for information only: it gives the same arithmetic for the official MXFP4
checkpoint, which the engine loads too.

| Item | Size |
|---|---:|
| Dense in VRAM, exact (GDP projections + router/latent + head in BF16, `qscale` linears FP8-B32) | about 7.2 GB |
| Dense in VRAM, GDP projections + head at Q8_0 | about 4.6 GB |
| KV (8 DSA layers, fp8 K+V, indexer K) | about 5 KB/token, 0.66 GB at 128K |
| GDP state (32 layers) | about 30 MB |
| Embedding (kept in RAM, rows gathered) | 1.6 GB BF16 |
| Experts at 3.3 bpw | 2.62 MB per expert, 14,336 experts, 37.6 GB |
| VRAM left for experts (16 GB − dense − KV − about 1.5 GB runtime) | 6.5–9 GB, i.e. 2,500–3,400 experts (17–24 %) |
| RAM for experts | about 29–31 GB, so it fits 64 GB with the OS |

**For information: the official checkpoint (MXFP4 experts, 4.25 bpw):**

| Item | Size |
|---|---:|
| Dense in VRAM | about 7.2 GB, as above |
| Experts at MXFP4 | 3,342,336 B per expert (w1, w2 at 1.5 MiB each, plus E8M0 scales), 14,336 experts, 47.9 GB |
| VRAM left for experts | 6.5–9 GB, i.e. 1,950–2,690 experts (14–19 %) |
| RAM for experts | 39–41 GB without host copies of the VRAM experts; 47.9 GB with them (LRU promotion keeps every expert in RAM) |
| RAM in all (experts + 1.6 GB embedding) | 41–49.5 GB, so it fits 64 GB with the OS |

The 3.3 bpw row "RAM for experts about 29–31 GB" also assumes no host copies. With LRU promotion on, it is 37.6 GB.
M4 decides whether promotion stays on.

Decode reads 10 × 28 = 280 experts per token (734 MB at 3.3 bpw). Whatever is not in VRAM runs on the CPU pool from
RAM. How fast that is depends on the VRAM hit rate from M4 and on the CPU i-quant kernels. For comparison, #10138
reports 82–88 % hits with 45 % of experts in VRAM (Q4_K_M, RTX 5080 + 4060 Ti, cobra91's numbers).

---

## 2. Prerequisites

- **Disk: resolved.** Model files go in `/run/media/erik/7092D9D692D9A0C0/strata-nano/` on the Kingston NVMe (641 GB
  free). That partition is the Windows install, so only that folder is touched (rules in CLAUDE.md). It is also much
  faster than the SATA drives for reading experts from disk. Speed measurements must say which drive the files were on.
- **RAM: resolved.** The 52.7 GB belonged to the user's software factory (its Strata server on port 8080, Qwen3.8-Flash-Next
  IQ3_S). `~/factory/factory/pause.sh` unloads the model and `resume.sh` continues; the details are in CLAUDE.md. On
  2026-12-18 at 14:58 the factory was already paused (by the user) and 58 GB were free.
- **Model licence**: read `LICENSE.md` of the official repo before publishing any quant.

---

## 3. Milestones

M0–M5 follow the requested order. Q (the quant) is a parallel track: it starts once M2's reference exists and must
finish before M4. Every milestone that changes numerics passes the CLAUDE.md layer-by-layer check.

### M0: Base branch and build (no model needed)

- Branch `nano/base` from `main` (`eb6613fa6`). Merge #10138 at a pinned SHA (`baf8bbfc0` or newer), then cherry-pick
  #10173's `ea5170824` and resolve the conflicts. Record both SHAs in this file.
- Add `gfx1101` to the NemoChonk HIP architecture list.
- Build `strata-nemochonk` and `nc_unit_test` for gfx1101. Run `nc_unit_test`, the main engine's
  `hip-compile` (#10173 changed shared `hip_compat` headers), `cmake-cpu`, and the Python tests of the PR.
- **Done when** the unit tests pass on the 7800 XT and `python tools/check` has no new failures
  (failed / not run reported separately).

**Result, 2026-12-18: done.** Branch `nano/base` (local, not pushed):

| Commit | What |
|---|---|
| `e68e36f5a` | Merge #10138 at `9213f4f3b` (the PR head that day; newer than `baf8bbfc0`) |
| `73652ecad` | #10173's `ea5170824` (author carrotciallo); conflict in `nc_kernels.cu` includes, both sides kept |
| `b4c411a9f` | gfx1101 in NemoChonk's default HIP target list |
| `6323d5a5f` | HIP compile fixes for code #10138 added after #10173's base: `--elastic` VMM through HIP's VMM API, IQ `__constant__` tables under `__HIPCC__` |
| `33d1e9058` | **Correctness fix:** HIP reports CC 11.x, so `sm_version >= 80` selected the CUDA-only MXFP4 tensor-core experts (bodies compiled out on HIP, 64-token groups the fallback cannot take). MXFP4 expert prefill at T >= 32 computed nothing on HIP; the unit test showed `cos=0.0000000`. Gated with `NC_HAVE_MXFP4_TC` |
| `499b66318` | Settings register entry `STRATA_TEST_MMPROJ` (read by `nc_unit_test`) |

- `nc_unit_test` (HIP 7.17.0, ROCm 10.2.0, RX 7800 XT gfx1101, `HIP_VISIBLE_DEVICES=0`): `ALL UNIT TESTS: PASS`.
  Skipped: the peer test (one GPU), the MXFP4 tensor-core test (not built for HIP). The elastic VMM test runs and passes
  on HIP.
- `python tools/check` (venv, `STRATA_CHECK_HIP_ARCHS=gfx1101`): **passed** cmake-cpu, hip-compile (the main engine for
  gfx1101 builds with the changed `hip_compat` headers), host-typecheck, host-test, host-build, docs, app-gate.
  **Failed** py-tests 8, py-serve 1, py-tools 21, snapshot 6. All 36 fail the same way on `main` eb6613fa6 with the same
  venv. 22 of them are git commits in temporary test repos hitting 1Password signing; they pass with signing off
  through the environment. The other 13 depend on this machine (CLAUDE.md lists them). **Not run:** cmake-metal
  (macOS), cuda-compile (no CUDA toolkit), py-optional (lab files not present).
- `terminal/tests/test_setup_nemochonk.py`: 23 passed.
- **Not checked:** any real model (M1); the CUDA build of these changes (no NVIDIA card here; the CUDA code paths are
  unchanged by design, but they were not compiled); vision on HIP (`nc_mmproj.hpp` uses a host softmax when
  `__CUDACC__` is undefined: slower, not wrong; to look at later).
- Noted for M2: the HIP build uses `-freciprocal-math -ffp-contract=fast -fgpu-flush-denormals-to-zero`, so its
  rounding differs from CUDA's. The reference gates in CLAUDE.md decide whether that matters.

### M1: Weights load

- Make sure the factory is paused and the RAM is free (CLAUDE.md). Download the official safetensors to
  `/run/media/erik/7092D9D692D9A0C0/strata-nano/`. Load with `strata-nemochonk`. Print a table of
  tensor name, shape, type, bytes and placement (VRAM / RAM), and the VRAM and RAM totals.
- Write the fp32 reference `terminal/ref/nemochonk_ref.py`: torch on the CPU, loading lazily from safetensors (one
  layer at a time, only the experts that were selected, dequantized from MXFP4). It writes the taps from CLAUDE.md.
  It is written from vLLM's model code and §1.5, not from #10138.
- Write `terminal/tools/nc_compare.py` (tap-by-tap table, first failing layer). Add the dump switch to the engine.
- **Testable without the full model:** the loader on a **tiny NemoChonk** (same per-head shapes, 6 sublayers
  `M-*EME`, 32 experts, top-10, random weights), written as safetensors + `params.json` and as GGUF. It runs through
  the engine, the reference, and llama.cpp at `80ca635e1` (llama.cpp's `test-llama-archs` builds such models for
  this arch). Check first whether the engine sizes its pools from the config or hard-codes 40/32/8/28 (comments in
  `nc_config.hpp` suggest fixed ranges).
- **Testable with one tensor:** fetch a single tensor by HTTP range from the official safetensors to settle §1.5
  item 7 (can the `qscale` be recomputed from the BF16 weights?).
- **Done when** the real model loads on the 7800 XT within the budgets in 1.7, and the tiny model loads in all three
  implementations.

**Result, 2026-12-18: done.** Machine: the 7800 XT box in CLAUDE.md (ROCm 10.2.0, `HIP_VISIBLE_DEVICES=0`), factory
paused. Code: `7cce1a3a5` (M1 commit on `312d09a49`) and `3394fac9d` (FP8-B32 storage of the qscale linears). Dumps are under `strata-nano/dumps/`.

*Checkpoint.* `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `734979ee6f2e51b194a223139ce58b00f7a6dde2` is in
`strata-nano/official/`: 4 shards, 63.29 GB, 60,861 tensors. `hf cache verify` checked all 10 files in the repo, and they
match. By dtype: BF16 13.49 GB, U8 (MXFP4 experts plus E8M0 scales) 49.63 GB, F32 (`qscale_weight`, router biases)
0.16 GB.

*Real model on the 7800 XT* (`strata-nemochonk --model official --prompt "The capital of France is" --gen 24
--ctx 4096 --expert-profile off --tensor-table ...`). The first load (`7cce1a3a5`) had 7.81 GiB (8.39 GB) of dense
weights in VRAM, 1.2 GB over 1.7. The reason was that the engine kept the 104 `qscale` linears (2.30 GiB) as BF16
after the E4M3 round trip, while 1.7 assumes FP8-B32. The engine now stores a BF16 weight whose qscale is a power of two
as FP8-B32 (E4M3 byte + E8M0 block scale, `qscale_to_fp8`). These are the same values at half the size:
- On the tiny model, all 31 float taps are bit-identical to the BF16 build.
- The E4M3 encoder matches the device decoder on all 252 non-zero finite bytes and on 2 million random values.

With that change:

| | Measured | Budget (1.7, MXFP4 table) |
|---|---:|---:|
| Load (warm page cache) | 15.3 s | |
| Dense weights in VRAM (tensor table, VRAM-only rows) | **6.80 GiB (7.30 GB)**; the engine reports dense = 7.06 GiB with its buffers | about 7.2 GB |
| Experts in VRAM | **2,548 / 14,336** (91 per MoE, 17.8 %), 7.93 GiB (8.51 GB) | 6.5–9 GB, 1,950–2,690 experts |
| KV + scratch, ctx 4096 | 0.11 GiB | |
| GPU memory in use after load (`cudaMemGetInfo`) | 15.59 of 15.98 GiB | 16 GB |
| Host experts (all 14,336: LRU promotion keeps a host copy) | 44.62 GiB (47.9 GB) | 47.9 GB with host copies |
| Host RSS (VmHWM) | 46.5 GiB (48.8 GB) | 41–49.5 GB in all |
| Output | " Paris. It is the largest city in France and one of the most visited cities in the world. …" | |
| Speed (MXFP4, no profile; not a benchmark) | pp 23 tok/s (6 tokens), tg 30 tok/s, VRAM expert hits 24 % | |

Dense and the experts in VRAM are within 1.7. The RAM is above the 3.3 bpw budget because these experts are MXFP4.
Available RAM before the load was 58 GB. The budget itself is checked with the fit test below.

*1.7 budget check: the 3.29 bpw fit test* (§4 item 6). llama.cpp `80ca635e1` converted the official checkpoint to
GGUF (`strata-nano/official-gguf/nano-mxfp4-bf16.gguf`, 58.0 GB, MXFP4 experts kept). Then `llama-quantize`
requantized it from MXFP4:
- experts: w1 (`ffn_up_exps`) Q3_K in all 28 MoE layers; w2 (`ffn_down_exps`) Q3_K in 18 layers and Q2_K in blocks
  25–37
- the 104 qscale linears: Q8_0
- everything else: as converted

The arguments are in `nano-builds/fit325-args.sh`. IQ3_XXS would need an importance matrix, and a fit test has none.
The output is `nano-fit329.gguf`, 46.1 GB. Loaded with `--promote 0 --expert-profile off --ctx 4096`:

| 1.7 line | Budget | Measured |
|---|---:|---:|
| Experts | 3.3 bpw, 2.62 MB per expert, 37.6 GB | **3.292 bpw, 2.589 MB, 37.12 GB** (34.57 GiB) |
| Dense in VRAM | about 7.2 GB | **7.32 GB** (6.82 GiB; GGUF tensor sizes without `token_embd`); the engine reports 7.16 GiB with buffers |
| VRAM left for experts | 6.5–9 GB, 2,500–3,400 experts (17–24 %) | **7.83 GiB (8.41 GB), 3,248 experts (116 per MoE, 22.7 %)** |
| RAM for experts | about 29–31 GB | **26.74 GiB (28.7 GB)** |
| Fits 64 GB with the OS | yes | **host RSS 28.6 GiB** (VmHWM 30.0 GB); GPU 15.57 of 15.98 GiB in use |
| Output | | " Paris. It is the largest city in France and one of the most populous cities in Europe. …" |
| Speed (not a benchmark) | | pp 33 tok/s (6 tokens), tg 28 tok/s, VRAM expert hits 23 % |

**Every line of the 1.7 budget holds.** This GGUF is a fit test: its quality was not measured, and it is not the Q
quant.

The tensor table is `dumps/official/tensors-fp8.tsv`, one row per checkpoint tensor. The BF16 build's table is
`tensors.tsv`.

| Placement | Tensors | Size |
|---|---:|---:|
| VRAM only | 1,055 | 6.80 GiB |
| VRAM + RAM (experts in a VRAM slot keep a host copy for LRU promotion) | 10,192 | 7.93 GiB in each place |
| RAM only (host experts, `tok_embeddings`) | 47,153 | 38.19 GiB |
| applied at load (`qscale_weight`, as the E8M0 scales of its FP8 weight) | 104 | |
| not loaded (MTP layer, vision encoder: not used by this path) | 2,357 | 4.86 GiB |

The biggest dense items are the GDP `wk` (1.69 GiB, 32 layers), `output` (1.50 GiB), GDP `wv` (0.84 GiB), and GDP
`wq` (0.56 GiB), all BF16. They have no qscale. The shared experts take 0.66 GiB in FP8-B32.

*Tiny NemoChonk* (`terminal/tools/nc_tiny_model.py`, pattern `M-*EME`, dim 1024, 32 experts, top-10, indexer top-64,
seed 1234; `strata-nano/tiny-a`, 352 tensors, plus `tiny-a-gguf/tiny-a-bf16.gguf` from llama.cpp's converter). It
loads and runs in all three: the engine (safetensors and GGUF), `terminal/ref/nemochonk_ref.py`, and llama.cpp
`80ca635e1` (CPU, through `terminal/ref/llamacpp_ids.cpp`). Prompt ids `1,17,256,4000,3,99,1024,7` (sha256 of the id
string `6932ab7b787cf6f5…`), 8 greedy tokens:

| Comparison (`nc_compare.py`) | Result |
|---|---|
| reference without qscale vs llama.cpp (llama.cpp drops the scales, 1.5 item 7) | ALL GATES PASS: logits cos 0.9999966, KL 3.4e-6, greedy identical |
| reference without qscale vs engine on the GGUF | ALL GATES PASS: KL 4.5e-6, greedy identical |
| reference with qscale vs engine on the safetensors | every tap passes up to `blk.2.router_logits` (cos ≥ 0.99996, rel ≤ 6.5e-3). Then `blk.2.topk_ids` flips 1 row (pos 7, score gap 3.2e-4 > the 1e-4 tie gate), and that token's `routed_out` differs. Logits KL 9.9e-4, argmax and greedy identical |

The reference is consistent with itself: one pass vs chunked prefill plus decode agree to about 2e-7 relative, with
the indexer active (100 tokens, top-64).

*Real model, first look (M2 work, reported here because it ran).* Reference vs engine on the prompt above (ids
`1,2599,9056,1398,10188,1460`, sha256 `c23dba079b1a87ad…`), 4 greedy tokens. Dumps: `dumps/official/ref-capital`,
`eng-capital`. Blocks 0–2 pass every tap (cos ≥ 0.999990, rel ≤ 4.3e-3), and so do the router logits of block 3
(cos 0.9999998). Last-position KL is 5.3e-5, the argmax is the same, and the 4 greedy tokens are identical.
**`nc_compare` fails**, first at `blk.4.topk_ids`: routing flips on near-ties with gaps of 1.3e-4 to 8.2e-4 (blocks 4,
8, 12, 13). After them the hidden states drift to rel about 1–3e-2 (`final_h` cos 0.99994). The engine's error before
the router is rel 3–4e-3, mostly from BF16 activations; the reference is fp32 throughout. So the 1e-4 tie gate is
tighter than the engine's own precision allows. Decided (§4 item 7): M2 uses the serve-mode reference. The options were: run the reference with
`--rounding serve` (BF16 at the points where vLLM rounds) as the parity reference, or widen the gate to the measured
router-key error. Do not hide the flips.
With FP8-stored qscale linears (`eng-capital-fp8`), the first failure is `blk.8.topk_ids` (gap 1.27e-4). There are
6 flips (blocks 8, 27, 28, 33, 34, 37; gaps 1.1e-4 to 3.0e-3), and `final_h` has cos 0.99987. Last-position KL is 1.0e-3,
with the same argmax and the same 4 greedy tokens. Engine vs engine (BF16 vs FP8 storage), the 24 greedy tokens are
identical and the KL is 1.0e-3. Which flips land on the last position decides this KL, so a single 6-token prompt says
little. The M2 prompt set is needed for a real number.

*Engine changes:*
- `--dump-taps DIR` writes the parity taps of the first prefill in the `nc-taps-1` format (`terminal/ref/nc_taps.py`),
  plus `logits`, `tokens` and `greedy`.
- `--tensor-table FILE` writes the TSV and prints totals, measured VRAM and RSS.
- BF16 weights with a power-of-two `qscale_weight` are stored as FP8-B32 (see above).
- The old ad-hoc dumps (`embed.bin`, `block_NN_streams.bin`, `final_norm.bin`, `logits_top32.txt`,
  `last_logits.bin`) are gone.

*Checks:* `nc_unit_test` on the 7800 XT: `ALL UNIT TESTS: PASS`. `tools/check --jobs 16` (venv,
`STRATA_CHECK_HIP_ARCHS=gfx1101`, git signing off through the environment): **passed** cmake-cpu, hip-compile,
host-typecheck, host-test, host-build, docs, app-gate. **Failed**, all on the CLAUDE.md known list: snapshot 6,
py-serve 1 (`test_telemetry_adl`), py-tools 4 (`test_qwen4_mtp_key_repair` 1, `test_setup_amd` 3), and py-tests 2
(`test_archive_gaps`, `test_connections`). Also failed: py-tests 3 that are not on the list (`test_tui3` 1,
`test_tui_stress_launch` 2). They send a real `GET /health` to the factory's server on 8080, which says
`loaded: false` while the factory is paused (CLAUDE.md). **Not run:** cmake-metal, cuda-compile, py-optional. The new
`terminal/tools/test_nc_compare.py` (7 tests, synthetic dumps) runs in py-tools and passes.

*Hard-coded sizes:* none blocks a smaller model. The engine sizes everything from `params.json`. `n_blocks == 40` appears
only in a 2-GPU split heuristic. The other fixed number that looked like a layer count is a matrix size in the cuBLAS
warm-up.

*1.5 item 7, settled:* `qscale = 2^ceil(log2(amax/448))` per 1×32 block. It matches 100 % on `layers.5.attention.wq`,
`layers.1.ffn.ffn.w1`, `layers.5.shared_experts.w2` and `layers.5.attention.indexer.wq_b` (amax/scale in [225, 448]),
so the scale can be recomputed from the BF16 weights.

*Findings for later milestones:*
1. **Tensor naming.** A MoE (`E`) is stored under its mixer's index (`layers.<mixer>.gate`, `.experts`,
   `.shortcut_moe_reader`). `E` positions have no tensors, and a dense FFN (`-`) has its own index. The engine already
   does this; the reference and the tiny-model writer follow it.
2. **Streams precision.** vLLM keeps the 3 residual streams in BF16 (`residual_in_fp32: false`). The engine keeps them
   in fp32. The reference's `--rounding serve` mode models BF16.
3. **Activation quant in Mistral serving** (decided: weights only, §4 item 8). In vLLM the 104 `qscale` linears are MXFP8: the
   activations are also quantized dynamically to E4M3 per 1×32 block (`quantization.qdynamic_act`). Decision 3 covers
   only the weights. The reference has `--act-mxfp8` to measure the effect; the engine does not do it.
4. **Not emulated** in the reference or the engine: vLLM's fp8 KV cache and fp8 indexer keys.
5. **Top-k ties.** Indexer scores are `relu(·)` sums and tie at exactly 0. `torch.topk` breaks ties in a way that
   depends on the tensor size, so the reference uses a stable sort (lower index wins). The engine can pick differently
   on such ties; `nc_compare` allows it only within the tie gate.
6. **`nemochonk.eprof`.** With `--expert-profile auto` (the default), the engine writes this file into the model
   directory. Use `--expert-profile off` for parity runs.
7. **qscale storage.** Done in M1: the `qscale` linears are stored as FP8-B32 (see above). With M ≤ 6 rows they run
   through the FP8 GEMV, whose accumulation order differs from the BF16 GEMM. On the real model that changes the
   taps from `blk.0.ffn_out` on by rel 6e-5, which is below the gates. Longer inputs dequantize to the same BF16 values
   as before.

### M2: Correct logits against the reference

- Prompt set: 6 short prompts, 1 tool-call chat, 1 prompt of 2,600 tokens (indexer active), 1 Chinese, 1 code.
  Tokenize with `mistral_common` and pass token ids (`--ids`), so tokenizer errors stay separate.
- Run the reference and the engine (BF16+MXFP4, every expert exact) and compare tap by tap.
- Tokenizer: compare `nc_tekken.hpp` with `mistral_common` on the same texts plus a fuzz set.
- **Testable without the full model:** all taps on the tiny model (engine vs reference vs llama.cpp); kernel-level
  tests (GDP 3-update recurrence, conv reorder, router with bias in score space, clamped ReLU² rounding, indexer
  top-k) against numpy; the tokenizer (needs only `tekken.json`, 30 MB). A **truncated real model** (the first
  block, or the first k layers, from one shard) checks real-weight numerics without loading 63 GB.
- **Done when** the gates in CLAUDE.md pass on every prompt, on HIP, for the real model.

**M2 result: done** (accepted 2026-12-19 with the aggregate gate, §4 item 11).
- Setup: commit `456d04950` (engine as of `3394fac9d`: FP8-B32 qscale storage), RX 7800 XT gfx1101 / Ryzen 7 7700X /
  64 GB, official BF16+MXFP4 weights.
- Prompts: `strata-nano/dumps/m2/prompts.json`, sha256 `798d81dc37042763a18747ff2510cb285e3271b8f3098ffad716b6c350c717fb`
  (10 prompts, one of 2,600 tokens).
- Dumps in `strata-nano/dumps/m2/`:
  - `eng`: engine, `--gen 64 --dump-rows 64`;
  - `ref-fp32` and `ref-serve`: unforced, `--gen 64`;
  - `ref-fp32-forced` and `ref-serve-forced`: forced to `eng`'s experts;
  - `*-score.tsv`: every position.
- *Tokenizer*: `nc_tekken.hpp` vs mistral_common on 5,036 texts (fixed, prompt texts, seeded fuzz): 0 differ.
- *Every position* (the deciding gate), against the fp32 reference:

  | | positions | top-1 | mean KL (top 64) | KL p99 |
  |---|---:|---:|---:|---:|
  | engine | 2,785 | 98.78 % | 0.00172 | 0.0146 |
  | serve-mode floor | 2,785 | 98.56 % | 0.00192 | 0.0192 |

- *Forced routing, per tap* (`nc_compare.py REF_FP32_FORCED ENG --floor SERVE_FORCED`): 8 of 10 prompts pass every
  tap. Two isolated misses:
  - `french`: blk.12 `mixer_out` rel 1.20e-2 (gate 1.20e-2), rows 3–5 at 0.017 vs the floor's 0.007; forced
    last-position KL 2.3e-4 (gate 1.0e-4).
  - `math`: blk.39 `mixer_out` 1.79e-2 (gate 1.55e-2), row 7 at 0.046 vs 0.023, and `ffn_out` 1.21e-2 (gate 1.08e-2).
  - Neither spreads: the later taps pass, and `math`'s KL is 8.4e-6.
  - Same-input check: the reference's mixer, run on the engine's own `attn_in`, differs from the engine's `mixer_out`
    by rel 4.4e-3 / 4.1e-3 against fp32 and 1.5e-3 / 1.3e-3 against serve rounding (`capital` blk.12: 4.3e-5). So
    the block's own compute is at the BF16 level. The misses come from earlier rounding that these rows amplify.
- *Unforced* (`nc_compare.py REF_FP32 ENG --floor SERVE`): last-position KL passes on 8 of 10 prompts. `count` (4.3e-4,
  gate 2.1e-4) and `french` (3.2e-4, gate 1.7e-4) miss after allowed router flips. With forced routing, `count`'s KL is
  1.2e-5.
- *Greedy, 64 tokens*: the same on 7 prompts. The other three differ only at near-ties: `capital` at token 63 (reference
  top-2 gap 0.024), `science` at 9 (0.060), `long` at 11 (0.028).
- *Tool fix found on the way*: `nc_compare` paired a forced reference's `topk_w` with the wrong experts. That made every
  MoE block fail; fixed in `456d04950`, with a regression test.

### M3: Greedy decode

- 64–512 token greedy runs on the same prompts, token-identical to the reference (near-tie flips listed). Check
  `--serve` and the HTTP server: chat template, `[THINK]`, `[TOOL_CALLS]`/`[ARGS]` (the bugs from #10138's reviews
  as regression tests).
- First speed baseline on this machine with the `--mtp 0` defaults: prefill and decode at 512 / 4K / 32K, VRAM and
  RAM, hit rate. Follow docs/BENCHMARK_PROTOCOL.md.
- **Testable without the full model:** greedy decode on the tiny model, compared with llama.cpp; the serve and
  parser tests (Python, no GPU).

**M3 results so far** (2026-12-18, commit `bc276ea6b` + `terminal/tools/nc_serve_check.py`, RX 7800 XT / 7700X /
64 GB, official BF16+MXFP4 weights, `--expert-profile off`; prompts `dumps/m2/prompts.json` sha256 `798d81dc…`):

- *Engine HTTP server* (`--port 8091 --host 127.0.0.1 --ctx 16384`): `/health`, `/v1/models`, and
  `/v1/chat/completions` work. Checked:
  - Plain chat with `reasoning_effort: low`: `reasoning_content` and `content` split correctly, `finish_reason: stop`.
  - A one-tool request: `finish_reason: tool_calls`, `get_weather` / `{"city": "Stockholm"}`.
  - The tool-result turn: the answer uses the result.
  - `reasoning_effort: none`: no reasoning field.
  - Streaming: 159 chunks, then `[DONE]`; same text as non-streamed.
- *`--serve` line protocol* (`tools/nc_serve_check.py`, greedy, 64 tokens). The requests are `capital`, `capital`,
  `toolcall`, `capital`, `code`, `toolcall`, so prefix reuse and switching prompts are exercised.
  - With `--promote 0`: every repeat gives the same tokens, and every first answer equals the fresh `--ids` run's
    greedy tokens. The tool call decodes to `[THINK]…[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Stockholm"}</s>`
    with valid JSON. PASS.
  - With the default `--promote 3`: `capital` changes on a repeat after another prompt, and its first answer differs
    from the `--ids` run. `toolcall` and `code` stay the same. Cause: dynamic promotion moves experts between the CPU
    and GPU kernels, and those round differently. On the tiny model, all experts in VRAM vs all on the CPU differ by
    rel 5e-7 (blk.1) and 5e-5 (blk.2) in `routed_out`; last-position logits are identical, and so is greedy. On the
    real model this flips near-ties: the reference's `capital` has top-2 gaps of 0.09 and 0.024 at tokens 61 and 63.
    So placement does change logits slightly, which M4's "placement must not change logits" rule forbids. Open for M4.
- *Speed baseline* (2026-12-19, commit `af464c368`, RX 7800 XT / 7700X / 64 GB, factory paused, nothing else
  running; `strata-nemochonk --bench --pp 512,4096,32768 --tg 128 --repeats 1 --ctx 33024 --expert-profile off`,
  defaults otherwise: `--mtp 0`, `--promote 3`, KV BF16, chunk 256). The bench prompt is the engine's repeated
  English+code text, so routing is easier than on real text; hit rates are from that prompt. One run each, not a
  benchmark-protocol run (docs/BENCHMARK_PROTOCOL.md is written for Qwen3.8 over HTTP; there is no Nano profile).

  | weights | quality KL | prefill 512 / 4K / 32K (tok/s) | decode (tok/s) | VRAM hits | dense in VRAM | expert slots/MoE | experts in RAM |
  |---|---:|---|---:|---:|---:|---:|---:|
  | official BF16+MXFP4 | 0 | 155 / 342 / 392 | 41.7–42.2 | 65–69 % | 7.38 GiB | 88 (17.2 %) | 44.6 GiB |
  | APEX-I-Compact | 0.0401 | 144 / 445 / 515 | 60.3–61.9 | 75–80 % | 3.44 GiB | 149 (29.1 %) | 39.8 GiB |
  | BK (ours, Q8_0 dense) | 0.0273 | 76 / 223 / 278 | 47.9–49.7 | 73–77 % | 5.05 GiB | 135 (26.4 %) | 37.8 GiB |
  | BA (ours, IQ3 up) | 0.0259 | 63 / 167 / 205 | 34.5–36.4 | 74–77 % | 5.05 GiB | 135 (26.4 %) | 37.8 GiB |
  | GA (ours, 3.3 bpw, fit dense) | 0.0386 | 47 / 118 / 146 | 27.6–30.3 | 68–74 % | 7.48 GiB | 111 (21.7 %) | 34.6 GiB |

  - i-quants are slow in this engine: BA differs from BK only in IQ3_S/IQ3_XXS up-projections and decodes 27 %
    slower. (The CPU pool has no AVX2 i-quant dot kernels, M4.)
  - The dense part costs decode time: it is read for every token. APEX's 1.6 GiB smaller dense part is about
    3.4 ms of its 16.4 ms per token at ~500 GB/s (unconfirmed estimate from sizes).
  - Prefill on K-quant experts is slower than on MXFP4; APEX's K-quant blocks are all Q3_K/Q3_K and it still
    prefills fast, so Q2_K (in BK's down projections) is the likely slow kernel (unconfirmed).
  - Confirmed with C1 (calibrated, only Q3_K/Q3_K or MXFP4/MXFP4 pairs, MXFP4 in blocks 12–15 and 32, Q8_0
    dense, 45.87 GB): KL 0.0305, prefill 120 / 355 / 417, decode 53.6–54.2. Dropping Q2_K gives +60 % prefill and
    +10 % decode over BK, for +0.003 KL.
  - These prefill numbers are cold: the bench's second repeat of C1 at 512 tokens prefilled 243 tok/s instead of
    123, with the experts promoted in the first run still in VRAM.
- *Python parser tests*: `terminal/tests/test_setup_nemochonk.py`, 23 passed (dialect, `[THINK]`,
  `[TOOL_CALLS]`/`[ARGS]`, malformed args, `render_v15_prompt` vs `nc_tekken.hpp`). #10138's review point about
  `[CALLS]` is fixed in the merged dialect (both tags are parsed).
- *Python server* (`serve/server.py --engine strata`) with Nano does **not start**. It needs a tokenizer pack
  (`vocab.json`, `merges.txt`, `token_type.json`). `_ensure_shape_tokenizer` builds one only for Hy4, Inkling and Ling.
  `strata_tokenizer.py` also has no split rule for Tekken: the GGUF says `tokenizer.ggml.pre = tekken-num3`
  (llama.cpp: numbers in right-aligned groups of 3, `ignore_merges`). This belongs to setup/launch wiring ("Later").
  Until then, the engine's own HTTP server is the way to serve Nano.

### Q: GSQ-RCO-style expert quant (parallel, gates M4)

- Q1 **Calibration.** Run the reference/engine on a calibration text set. Collect per-expert input activations
  (importance matrix) and the routing counts. The routing counts are also M4's profile.
- Q2 **Sensitivity.** For each (layer, up/down) group and each candidate type, quantize only that group and measure
  the KL increase on held-out text. Use the latent-space inputs; each layer can be done on its own.
- Q3 **Allocation.** A knapsack over the groups under the budget (3.3 bpw total for experts). Write the GGUF (dense part as in 1.7), verify that the engine matches the reference *on
  the quantized weights* (CLAUDE.md rule 5), then measure quality against BF16+MXFP4: KL and top-1 on a fixed text
  set (the repo's `quant_quality` texts re-tokenized with Tekken, if the set ships raw text; to check).
- Compare against existing GGUFs at nearby size (`ggml-org` IQ2_M 37 GB, the Unsloth or APEX files) with the same
  yardstick. Ship ours only if it is better at equal size.
- **Testable without the full model:** the quantizer and its round trip (quantize, write GGUF, the engine's dequant
  equals gguf-py's) on the tiny model and on single real expert tensors; the allocation code on synthetic
  sensitivities.

**Q so far** (2026-12-18, commit `bc276ea6b`, same machine):

- *Yardstick* (`tools/nc_quality.py`, `strata-nemochonk --score`). The quality set is `data/quant_quality/v1` (5
  segments) re-tokenized with Tekken, BOS + 1,000 tokens each: `strata-nano/quality/set.nc.ids.json`, sha256
  `b2c70b79…`. The reference run is the official BF16+MXFP4 weights (`quality/official-bf16mxfp4.tsv`). Scoring
  matches the fp32 reference on the tiny model (top-64 log-probs within 7.5e-3, same argmax).
- *Baseline*: the M1 fit-test GGUF (3.29 bpw: w1 Q3_K, w2 Q3_K/Q2_K, no imatrix): **top-1 90.33 %, mean KL 0.0589,
  KL p99 0.568, PPL 3.641 vs 3.537** (+2.9 %). Per segment: code 94.7 % / 0.045, docs 84.6 % / 0.074, English 84.0 % /
  0.094, multilingual 92.7 % / 0.044, agent 95.7 % / 0.037.
- *Calibration text* (`tools/nc_calib_text.py`):
  - Sources: bartowski's public `calibration_datav3.txt` (sha256 `200e109b…`) plus repo code and docs, a third of them
    in v15 chat form. Files that overlap the quality set are skipped.
  - Every 10th piece is held out: imatrix text 80,072 tokens (`calib/calib.txt`, sha256 `ae86596a…`); held-out
    11,572 tokens (`calib/heldout.txt`, sha256 `3d4bfeae…`), of which the first 8,192 are used for sensitivity.
- **Finding: i-quants are biased on the down projection.** On these MXFP4-derived weights, the rounding error of IQ2_XS,
  IQ2_S, IQ3_XXS and IQ3_S has a per-row mean of 0.05–0.15 of its RMS. The w2 input (ReLU²) is never negative, so that
  bias adds up over the 4,096 columns instead of cancelling.
  - Real experts (blocks 3, 20, 37; experts 5 and 300; synthetic input x ~ N(0,1)²; output error / weight error):
    | Type | Block 3 | Blocks 20/37 |
    |---|---|---|
    | IQ3_S | 1.9–2.5 / 0.031 | 0.21–0.42 / 0.021 |
    | IQ3_XXS | 0.87–1.15 / 0.043 | |
    | IQ2_S | 8.6–11 / 0.11 | |
    | Q3_K | 0.009–0.019 / 0.022 | |
    | Q2_K | 0.03–0.05 / 0.08 | |
  - On w1 (signed input), every type's output error equals its weight error.
  - So K-quants (or MXFP4) for `ffn_down_exps`, and i-quants only for `ffn_up_exps`. How large the effect is on real
    activations is measured by the sensitivity run (`tools/nc_qsens.py`, real inputs).
  - Unconfirmed: GGUFs that use i-quants for `ffn_down_exps` may lose quality this way.
- *MXFP4 kept as is*: ggml re-quantizes MXFP4 values exactly (0 of 49,152 values differ). MXFP4 is therefore a
  4.25 bpw candidate with zero error, and it beats IQ4_XS.
- *Second yardstick, llama.cpp* (`llama-perplexity --kl-divergence`, 80ca635e1 CPU build): the five quality-set
  texts joined (`quality/qset-v1.txt`, sha256 `f68561e8…`), 7 chunks of 1,024 tokens, base logits from the BF16+MXFP4
  GGUF (`quality/kld-base-mxfp4.bin`, PPL 3.3476). The two yardsticks agree to within their noise, so the engine's
  `--score` measures what llama.cpp measures.
- *Published GGUFs at about this size* (downloaded to `strata-nano/ext/`, 2026-12-19):

  | GGUF | file | experts (up/down) | rest | llama.cpp KL / same top / PPL ratio | engine KL / top-1 / p99 |
  |---|---:|---|---|---|---|
  | M1 fit test (ours, no imatrix) | 46.1 GB | Q3_K / Q3_K+Q2_K, 3.29 bpw | Q8_0 + BF16 | 0.0622 / 91.19 % / 1.027 | 0.0589 / 90.33 % / 0.568 |
  | ggml-org Q2_K | 44.2 GB | Q2_K / MXFP4 everywhere, 3.44 bpw | Q8_0 | 0.2289 / 83.31 % / 1.189 | (engine refuses the mixed pair) |
  | mudler APEX-I-Compact | 46.2 GB | MXFP4 in 12 blocks, Q3_K/Q3_K in 16, 3.79 bpw | Q6_K/Q4_K | 0.0424 / 92.12 % / 1.026 | 0.0401 / 92.15 % / 0.345 |

  - ggml-org's Q2_K puts the 2.6 bpw on `ffn_up_exps` and keeps the down projection exact; it is far worse than
    the fit test at 5.6 GB more. The engine takes a block's experts only both MXFP4 or both K/i-quants, so it cannot
    load that file; `nc_qsens.py alloc` therefore picks one (up, down) pair per block under the same rule.
  - **APEX-I-Compact is the same file size as the fit test and better** (KL 0.042 vs 0.062). The bytes are split
    differently: the fit test has 37.1 GB of experts and 8.9 GB of dense weights (BF16 GDP projections, head and
    embedding; Q8_0 `qscale` linears); APEX has 42.7 GB of experts (3.79 bpw) and 3.5 GB of dense weights (Q6_K
    head, shared expert and dense FFN; Q4_K attention and embedding). So at equal size, bits are worth more in the
    experts than in the dense part, as long as the dense part's own cost stays small.
  - Our budget stays as decided (experts 3.3 bpw, dense exact, 1.7). The comparison that counts for it is ours
    against the fit test at the same budget. Measured below as well: what the dense part costs at Q8_0 and at
    APEX's Q6_K/Q4_K (experts kept MXFP4, so only the dense part differs). With those numbers the dense/expert split
    is a choice for the user (fewer dense bytes also means more experts in VRAM, see M4).
- *Dense part alone* (experts kept MXFP4; KL / top-1 vs the official weights on the quality set):

  | dense part | dense size | from the raw BF16 GGUF | from the qscale-patched GGUF |
  |---|---:|---|---|
  | fit test's (BF16 GDP/head/embedding, Q8_0 qscale linears) | 8.9 GB | 0.00489 / 97.20 % | **0.00214 / 98.16 %** |
  | all Q8_0 (head and embedding too) | 5.5 GB | 0.00505 / 96.74 % | 0.00253 / 97.78 % |
  | APEX's Q6_K/Q4_K | 3.5 GB | 0.01654 / 94.75 % | |

  Most of the dense part's error was the converter keeping the 104 qscale linears as raw BF16. Mistral serves them
  E4M3-rounded (rule 6). `tools/nc_gguf_qscale.py` writes the round trip into the BF16 GGUF
  (`official-gguf/nano-mxfp4-bf16-qs.gguf`; all 104 tensors checked bit for bit against the checkpoint first). On the
  tiny model the engine on the patched GGUF passes every strict gate (KL 4.1e-6); the unpatched one fails from
  `blk.0.ffn_out` on. After the patch, BF16 for the rest of the dense part is worth only 0.0004 KL over Q8_0.
- *Allocation, first try* (`nc_qsens.py sens` on the held-out text with the imatrix, then the knapsack on `err`):
  candidate A (3.30 bpw) measured KL 0.0588, the same as the fit test, and worse than one pair everywhere (U:
  IQ3_XXS up / Q3_K down, 3.25 bpw, KL 0.0557). The error relative to the streams treats every block alike, but it
  does not say how much of a block's error reaches the output.
- *Calibration against the output* (`nc_qsens.py gain`): seven GGUFs, each with Q3_K/Q2_K in one group of 4 blocks
  and MXFP4 elsewhere. Extra KL per group: 0.0046 (blocks 3–7), 0.0087, 0.0127, 0.0080, 0.0086, 0.0087, 0.0065
  (33–37). Per unit of `err`, the late groups cost up to 13x more (gain 5.9e-3 for blocks 3–7, 7.5e-2 for 28–32).
  `alloc --gain` minimises the predicted KL. The prediction is within 2 % for K-quants; with i-quants it comes out
  8–15 % low.
- **Results** (all from the patched GGUF unless marked; same imatrix; quality set; reference = official weights):

  | GGUF | file | experts | dense | KL | KL p99 | top-1 | PPL (ref 3.537) |
  |---|---:|---|---|---:|---:|---:|---:|
  | fit test (raw, no imatrix) | 46.07 GB | Q3_K / Q3_K+Q2_K, 3.29 bpw | fit | 0.0589 | 0.568 | 90.33 % | 3.641 |
  | A (raw) | 46.15 GB | stream-relative alloc, 3.30 | fit | 0.0588 | 0.490 | 90.15 % | 3.661 |
  | U (raw) | 45.59 GB | IQ3_XXS / Q3_K, 3.25 | fit | 0.0557 | 0.490 | 90.59 % | 3.678 |
  | GK | 46.07 GB | calibrated, K-quants + MXFP4 in 6 blocks, 3.29 | fit | 0.0414 | 0.364 | 91.83 % | 3.621 |
  | **GA** | 46.12 GB | calibrated, IQ3_S/IQ3_XXS up, Q2_K/Q3_K down, MXFP4 in 6 blocks, 3.30 | fit | **0.0386** | 0.346 | 92.15 % | 3.597 |
  | **BK** | 46.03 GB | calibrated, K-quants + MXFP4 in 13 blocks, 3.60 | all Q8_0 | **0.0273** | 0.229 | 93.39 % | 3.580 |
  | APEX-I-Compact (published) | 46.19 GB | MXFP4 in 12 blocks, Q3_K/Q3_K, 3.79 | Q6_K/Q4_K | 0.0401 | 0.345 | 92.15 % | 3.596 |

  GA is the decided budget (experts 3.3 bpw, dense as in 1.7) and beats APEX at the same size. BK keeps the file
  size and moves 3.45 GB from the dense part to the experts; it is 32 % below APEX's KL.
  BA (BK's budget with IQ3 up-projections) is 0.0259; C1 (only Q3_K/Q3_K and MXFP4 pairs, the fast kernels, see
  M3) is 0.0305 at 45.87 GB. Dense Q6_K (experts MXFP4) costs 0.0049, against Q8_0's 0.0025.
- *Rule 5 on C1* (2026-12-19, commit `5b7fb3ba9`; the M2 prompt set `dumps/m2/prompts.json`, sha256 `798d81dc…`,
  all 2,785 positions; `strata-nano/dumps/q5/`). The engine (`--promote 0`) against the fp32 reference on the same
  GGUF (`nemochonk_ref.py --weights-gguf`), with the serve-mode reference on the same GGUF as the floor:

  | | engine | floor (serve) | aggregate gate |
  |---|---:|---:|---|
  | mean KL | 0.00269 | 0.00350 | pass |
  | KL p99 | 0.0230 | 0.0247 | pass |
  | top-1 | 98.17 % (51 misses) | 98.24 % (49 misses) | **fails by 2 positions** |

  KL and p99 are below the floor, and the top-1 difference of 2 out of about 50 misses is inside counting noise
  (about ±7), but the gate as written fails. The reference has the engine's exact weights. It does not model the
  Q8_1 rounding of the expert activations in the K-quant kernels (`--act-q8` does; not run on the real model).
  For comparison, the official weights in M2: engine 0.00172 / 0.0146 / 98.78 % vs floor 0.00192 / 0.0192 / 98.56 %.

### M4: Expert placement by routing profile

- Build an expert profile (Q1's routing counts, the format `--expert-profile` takes) for chat, code and agent text.
  Simulate offline (Python, from a routing trace) the hit rate against the number of VRAM slots: static top-N by
  profile, LRU, static + LRU.
- Then measure on the card: decode/prefill and hit rate for profile on/off and for the slot counts that fit 16 GB at
  32K and 128K context. Also measure the dense option from 1.7 (exact 7.2 GB vs Q8_0 4.6 GB, which leaves 2.6 GB more
  for experts), with the KL cost of the Q8_0 dense part.
- If profiling shows the CPU pool is the bottleneck: AVX2/AVX-512 i-quant dots for `nc_cpu_mxfp4.cpp` (Zen 4 has
  AVX-512 VNNI). These must match the scalar kernels bit for bit, tested like `ling32_cpu_expert`.
- **Done when** the default placement is the fastest measured one, and the numbers are recorded with the machine and
  commit. Placement must not change logits: the dumps with placement on and off must be identical.
- **Testable without the full model:** the offline hit-rate simulator; the bit-exactness of the CPU kernels against
  the scalar and GPU kernels on random blocks.

**M4 so far** (2026-12-19, `tools/nc_eprof.py`, commit after `7f1e9526d`):
- *Profile*: `strata-nano/quant/calib.eprof`, the imatrix's routing counts on the 80k-token calibration text. 22.36M
  expert uses; 37 of 14,336 experts never used.
- *Offline hit rate*: the held-out trace (`calib/heldout-taps`, 8,192 tokens of other text, all 28 MoE layers),
  replayed token by token. Share of expert uses found in VRAM:

  | slots/layer | VRAM experts | static (profile) | LRU | promote 3 | best static |
  |---:|---:|---:|---:|---:|---:|
  | 64 | 1,792 | 40.6 % | 71.0 % | 68.4 % | 49.0 % |
  | 91 | 2,548 (official BF16+MXFP4 load) | 48.7 % | 77.3 % | 75.1 % | 57.9 % |
  | 116 | 3,248 (3.29 bpw fit test) | 55.4 % | 81.5 % | 79.5 % | 64.6 % |
  | 150 | 4,200 | 63.0 % | 85.8 % | 84.0 % | 72.1 % |
  | 200 | 5,600 | 71.9 % | 90.2 % | 88.6 % | 80.6 % |
  | 256 | 7,168 | 80.1 % | 93.5 % | 92.2 % | 87.7 % |

  Routing has strong locality from token to token, so dynamic promotion beats even the best fixed set for this text by
  about 15 points. A profile helps only the cold start. What remains to measure on the card: the PCIe cost of the
  swaps (this replay counts hits, not time), and the numerics issue from M3 (promotion makes outputs depend on
  history at the near-tie level).
- *On the card* (C1, bench prompt, `--pp 512,4096 --tg 256`, 2026-12-19, commit `f13ede589`):

  | placement | prefill 512 / 4K | decode | VRAM hits |
  |---|---|---:|---:|
  | static (`--promote 0`), no profile | 118 / 120 | 39.5 / 42.3 | 27 % |
  | static, calibration profile | 147 / 140 | 45.3 / 48.6 | 36–42 % |
  | `--promote 1` | 124 / 308 | 54.5 / 53.6 | 75 % |
  | `--promote 3` (default) | 120 / 355 | 53.6–54.2 | 73–77 % |
  | `--promote 3` + calibration profile | 154 / 327 | 54.9 / 53.8 | 76 % |
  | `--promote 8` | 125 / 380 | 57.5 / 54.4 | 72–75 % |

  Single runs; differences of a few percent are within run-to-run noise (not measured). Dynamic promotion is worth
  about 30 % in decode and almost 3x in prefill, as the simulator predicted; the profile helps a cold start.
- *Placement changes the numbers slightly.* C1 scored on the quality set with `--promote 3` against `--promote 0`:
  KL 0.0021 between the two runs, top-1 agreement 98.2 %; against the official weights 0.0307 vs 0.0305. That is
  the BF16 floor's size (0.0019 on the M2 set), and quality is unchanged, but it breaks this milestone's rule that
  placement must not change logits. The cause is that the CPU and GPU expert kernels round differently (M3).
  Keeping the rule means bit-identical CPU and GPU kernels; relaxing it to "within the floor, quality unchanged" is
  the user's decision (asked 2026-12-19).

### M5: MTP

- Load the MTP layer (from the official checkpoint, or ggml-org's separate GGUF). Check the MTP taps against the
  reference. Check that MTP on and off give identical greedy output. Test rollback (3 GDP updates per token) at
  every acceptance length.
- Measure acceptance and decode at depth 1–3. With heavy offload, MTP verify batches touch more cold experts, and
  cobra91 measured MTP *slower* at 50 % VRAM experts (#10138). Turn it on by default only if it is faster here.
- **Testable without the full model:** the rollback and acceptance logic on the tiny model with an MTP layer
  (llama.cpp #35025 checked partial rollback against a direct decode the same way: max logit difference 4.8e-6).

**M5 results** (2026-12-19, commit `f13ede589`):
- *Tiny model with an MTP layer* (`nc_tiny_model.py --mtp 3 --mtp-identity`, `strata-nano/tiny-mtp`; drafts accepted
  8–12 %): greedy is identical with MTP off and at depths 1–3 for 64 tokens. Over 512 tokens the sequences part at
  near-ties: the first split (prompt `1,1500`, step 25) has a reference gap of 0.0046 in log-prob, and MTP on picks
  the reference's argmax there. `tools/nc_mtp_forced.py` teacher-forces the fp32 reference along each engine
  sequence. Steps where the engine's token is not the reference's argmax have gaps of at most 0.129 (MTP off),
  0.098 (MTP on) over 3 prompts x 512 tokens. MTP on is as close to the reference as MTP off, so the rollback
  shows no error. The small-gap misses come from the decode path's BF16 state over 512 steps, with or without MTP.
- *Speed on real prompts* (C1, MTP layer from the official checkpoint `--mtp-dir`, greedy 256 tokens, `--promote 3`):

  | prompt | off | depth 1 | depth 2 | depth 3 | adaptive, depth 2 | adaptive, depth 3 |
  |---|---:|---:|---:|---:|---:|---:|
  | story | 56.0 | 59.0 (58 % acc.) | 52.5 | 52.9 | 54.8 | 56.7 |
  | code | 57.5 | 71.2 (98 %) | 77.8 | 73.3 | 69.9 | 66.4 |
  | toolcall (60 tokens) | 51.4 | 54.6 | 52.7 | 54.0 | 53.9 | 52.3 |
  | long (2,600-token prompt) | 55.1 | 62.3 | 63.3 | 62.6 | 63.7 | 61.2 |

  Depth 1 is the only setting that is faster than MTP off on every prompt (+5 % to +24 %). Depth 2 is best for code
  but slower than off on prose. So the proposed default is MTP on at depth 1.

### Later (not in this plan)

`strata launch` / setup / TUI wiring for gfx1101 (#10138 gates NemoChonk setup to CUDA), vision, upstream PRs
(`[Engine]` titles, one problem per PR, the whole check, per CONTRIBUTING.md).

---

## 4. Decisions (2026-12-18)

1. Expert budget: **3.3 bpw** (IQ3_S level).
2. Base: **#10138 + #10173**. Merge #10138 at a pinned SHA, cherry-pick #10173's HIP commit, add gfx1101 (M0).
3. `qscale` linears: **Mistral's E4M3 round trip** in both the reference and the engine.
4. Model files: **the NVMe**, in `strata-nano/` only. Nothing else on the Windows partition is touched.
5. RAM: **pause the software factory** with `~/factory/factory/pause.sh` (it unloads the model) before full-model
   runs, and `resume.sh` afterwards, unless the user paused it themselves. Our servers never use port 8080.
6. M1's RAM budget (decided after M1's first loads): check the stated 1.7 budget (experts at 3.3 bpw, RAM for experts
   29–31 GB) with a **3.25 bpw fit-test GGUF**. The official experts are requantized with llama.cpp (w1 Q3_K, w2 IQ3_XXS,
   qscale linears Q8_0) and loaded with `--promote 0`. This is a fit test only: its quality is not judged, and it is
   not the Q quant.
7. M2's parity reference: **`nemochonk_ref.py --rounding serve`** (BF16 where Mistral's vLLM rounds), with the
   CLAUDE.md gates unchanged. Remaining near-tie flips are reported. The fp32 reference stays available.
8. Activations of the `qscale` linears: **weights only**. No MXFP8 activation quant in the engine. Its effect is measured
   once with the reference's `--act-mxfp8` and recorded.
9. The factory **stays paused through M2**. It is resumed when M2 is reported done.
10. M2's real-model gate (replaces item 7 after measuring the floor): the **noise-floor gate against the fp32
    reference**, as written in CLAUDE.md rule 3. The serve-mode reference turned out to be as far from fp32 as the
    engine is, so it is the floor, not the reference.
11. M2's real-model gate (2026-12-19, after measuring): the **aggregate gate** in CLAUDE.md rule 3. Mean KL and KL p99
    over every prompt position at most the floor's, top-1 at least the floor's. Per-prompt misses count only when a
    same-input check shows local error above the BF16 level. M2 is accepted under it.
12. Serving (2026-12-19): Nano is served with the engine's own HTTP server (`strata-nemochonk --port N`) for now. The
    Python server needs a Tekken (`tekken-num3`) tokenizer pack, which comes with the launch/setup wiring ("Later").
13. Factory (2026-12-19, replaces item 9): it **stays paused until the whole plan is done** (Q, M4, M5). It is then
    resumed with `resume.sh`, and the user is notified.
14. Default quant (2026-12-19, replaces item 1's budget): **C1**, `strata-nano/quant/qs-C1-3.60.gguf` (45.87 GB).
    Experts 3.58 bpw: Q3_K/Q3_K, with MXFP4 in blocks 12–15 and 32 (calibrated allocation, `nc_qsens.py alloc --gain
    --types q3_k,mxfp4 --bpw 3.60`). The dense part is all Q8_0, from the qscale-patched BF16 GGUF. It is the same file
    size as the 3.3 bpw budget with exact dense, but better and faster: KL 0.0305 vs the official weights (APEX-I-Compact
    0.0401, fit test 0.0589), decode 54 tok/s without MTP.
15. Placement (2026-12-19, replaces M4's "placement must not change logits"): placement may change logits up to about the
    BF16 floor, as long as quality against the official weights is unchanged. Measured on C1: promote 3 vs promote 0,
    KL 0.0021 between them; quality 0.0307 vs 0.0305. Dynamic promotion (`--promote 3`) stays the default.
16. MTP (2026-12-19): **on by default, depth 2** (best for code at +35 %; on prose 52.5 vs 56.0 tok/s off). The MTP
    layer comes from the official checkpoint (`--mtp-dir`).
17. C1's rule-5 top-1 (98.17 % vs the floor's 98.24 %, 51 vs 49 misses) is accepted as counting noise. KL and p99 are
    below the floor.
18. Default weights (2026-12-19, replaces item 14): **MXQ8**, `strata-nano/quant/qs-MXQ8.gguf` (53.39 GB): the official
    MXFP4 experts untouched, every non-expert matrix Q8_0 (`q-dense-q8-args.sh`), from the qscale-patched BF16 GGUF.
    Quality set vs the official weights: **KL 0.00253, p99 0.0256, top-1 97.80 %, PPL 3.538** (ref 3.537); C1 0.0303 /
    0.283 / 92.69 % / 3.600. Speed over HTTP with MTP depth 2 (commit `18d0d1123`): prefill 4K 1,126 / 32K 1,066
    tok/s, decode 4K 57.0 / 46.5 (T 0 / T 1), 32K 52.0 / 45.7; C1 1,266 / 1,181, 61.0 / 51.9, 58.1 / 48.1. Unsloth
    publish the same recipe as UD-Q4_K_XL (53.38 GB, KL 0.0016 on their own texts against their UD-Q8_K_XL; their
    UD-Q3_K_XL, 49.9 GB, KL 0.0081, UD-IQ3_XXS, 41.4 GB, KL 0.0418): on our set the recipe reads about 1.5x higher.
19. MXQ8's rule-5 aggregate miss is accepted (2026-12-19). M2 prompts, references on the MXQ8 weights
    (`dumps/q7/`, prompts sha256 `798d81dc…`, segs `c27a6276…`), `--promote 0`: engine mean KL 0.00244, p99 0.0220,
    top-1 98.28 % against the floor's 0.00185, 0.0185, 98.38 %. Per tap with forced routing (`dumps/q7/taps`,
    toolcall) **every gate passes**, so each block's own compute is at the BF16 level. Not caused by the new kernels
    (the path before them: 0.00237) nor by Q8_0 rounding (an fp32 prefill GEMM: 0.00251). One run varies by about
    +-0.0002: the engine on the official safetensors scores 0.00187-0.00197 (floor 0.00192), on the BF16 GGUF
    0.00201-0.00231.
20. Speed goal "at least as good as QFN" (2026-12-19, commits `7993afa03` .. `cebd7435a`). Speed cells over HTTP,
    MXQ8, MTP depth 2, `--chunk 4096`, RX 7800 XT / 7700X / 64 GB, factory paused; prompt tok/s / decode tok/s at
    T 0 and T 1:

    | cell | Nano T 0 | Nano T 1 | QFN T 0 | QFN T 1 |
    |---|---|---|---|---|
    | short | 226 / 70.2 | 226 / 60.6 | 160 / 60.8 | 163 / 56.4 |
    | 4K | 1,814 / 64.6 | 1,812 / 56.3 | 1,048 / 56.5 | 1,045 / 55.6 |
    | 32K | 1,706 / 60.4 | 1,684 / 59.0 | 1,487 / 60.6 | 1,632 / 54.9 |

    Every cell reaches QFN except **32K T 0 decode**: 60.4 in that run, but 57.5-59.4 in the repeats (3 runs: 57.5,
    57.6, 59.4). The MTP step at 32K takes the same time as at 4K (about 34 ms); the difference is MTP acceptance on
    that prompt (46-54 % vs 52-57 % at 4K). The decode step is bound by the cold experts on the CPU (RAM bandwidth):
    the host waits about 0.3 ms per MoE layer for the CPU, about as long as for the GPU, and a shorter GPU path (the
    multi-row DSA top-k) did not change the step rate. Next levers: more VRAM slots (the chunk-4096 scratch is about
    300 KB per token), fewer launches per step, a faster CPU expert kernel. MTP depth 3 (4K 62.0, 32K 56.7), chunk
    3072 (4K prefill 1,639, 32K decode 57.3) and 8 or 15 CPU threads (15: 22.6 MTP steps/s vs 30.3 at 13) were no better.
    What changed: padded prefill GEMMs on HIP (hipBLASLt runs K % 256 == 0 at a third of the speed), 2-launch GDP
    projections, the GDP WY scan kernel, WMMA DSA indexer scores, MXFP4 expert launches in pieces (smaller MoE scratch,
    so chunk 4096 fits), cold-expert streaming from 32-token chunks and in decode, the CPU/stream split retuned, the
    sampled MTP verify with GPU candidates (min_p or top_k). Numerics: per-tap forced-routing checks pass on the long
    prompt (`dumps/q9`, `dumps/q10`); rule-5 aggregate runs at 0.00229-0.00305 mean KL (floor 0.00185), the spread
    coming from the toolcall prompt, as in decision 19.
    Later the same day: an AVX-512 VNNI CPU expert kernel (int16 activations per 32-block; the CPU experts of a
    3-expert x 3-token step 290 -> 204 us) and a gathered MTP draft head (32,768 rows: frequency-ranked seed plus the
    context's tokens; about 6 % more MTP steps/s, 1 VRAM slot per MoE layer). Speed cells, 3 reps each:

    | cell | Nano T 0 | Nano T 1 | QFN T 0 | QFN T 1 |
    |---|---|---|---|---|
    | short | 246 / 78.4 | 247 / 64.7 | 160 / 60.8 | 163 / 56.4 |
    | 4K | 1,810 / 70.2 | 1,812 / 62.5 | 1,048 / 56.5 | 1,045 / 55.6 |
    | 32K | 1,716 / 63.0 | 1,720 / 62.7 | 1,487 / 60.6 | 1,632 / 54.9 |

    **Every cell now reaches QFN** (median of 3; 32K T 0 runs 63.0, 59.1, 63.5). Numerics of the int16 kernel: long
    prompt per tap with forced routing ALL GATES PASS (`dumps/q12`, logits KL 2.41e-4, gate 2.66e-4); rule-5 aggregate
    (`dumps/q11`) mean KL 0.00234 / 0.00304, p99 0.0178 / 0.0183, top-1 98.60 / 98.38 %, long segment 0.00125 /
    0.00124 (floor 0.00133); the fp32 kernel in the same session 0.00269 / 0.0185 / 98.46 %, the band of decision 19.
    Decode trace (rocprofv3, 512-token prompt): the GPU is busy 66 % of a step; about 1,090 launches per step leave
    16 % in sub-20 us gaps, and host waits (router, CPU experts) another 17 %. Fewer launches (fusion, graphs) are
    the next lever.
    Long context (same build, `nc_speed_cells.py --cells 64k,128k,256k`, 1 rep each; speed only, output quality past
    2,600 tokens is not checked against a reference): KV and indexer keys cost about 11 KiB per token of `--ctx`,
    taken from the expert slots.

    | --ctx | slots / MoE layer | prompt tokens | prompt tok/s T 0 / T 1 | decode tok/s T 0 / T 1 |
    |---|---|---|---|---|
    | 131,072 | 76 | 62,874 | 1,571 / 1,614 | 59.1 / 61.2 |
    | 131,072 | 76 | 120,945 | 1,439 / 1,461 | 63.2 / 59.2 |
    | 262,144 | 60 | 245,801 | 1,209 / 1,220 | 57.9 / 56.1 |

    `--ctx 524288` loads with 29 slots per MoE layer (not timed); `--ctx 1048576` (the model's maximum) does not fit in
    16 GB.
21. Long context (2026-12-20). `--elastic 1` (CUDA/HIP VMM KV that borrows expert slots) did not work on HIP: ROCm
    reports a 4 KiB VMM granularity, but every `hipMemCreate` takes 2 MiB, so 4 KiB chunks cost 512x (0 expert slots at
    load). Fixed with 2 MiB chunks on HIP, and the KV growth now leaves the load's VRAM headroom free (before, it used
    it up and later allocations failed at 64K tokens). `--kv q8_0`: the attention kernel decodes the 8-bit rows to fp32
    in shared memory (bit-identical to the old kernel, unit test), prefill loss 14-23 % -> 5-9 %.
    Quality of `--kv q8_0`: per tap with forced routing on the 2,600-token prompt ALL GATES PASS (`dumps/q14`, logits KL
    2.43e-4, gate 2.87e-4; DSA mixer_out rel 8.5e-3 vs floor 7.1e-3); rule-5 aggregate (`dumps/q13`) mean KL 0.00251 /
    0.00211, p99 0.0182 / 0.0190, top-1 98.13 / 98.42 %, long 0.00127 / 0.00136 (floor 0.00133); at 120,899 tokens
    (`dumps/q15`, text sha256 c68eee07395fe620, no reference that long) 8-bit vs BF16 KV KL 0.00065 against 0.00061
    between two BF16 runs, top-1 99.51 vs 99.50 %, flat along the context.

    | --ctx | KV | prompt tokens | prompt tok/s | decode tok/s | VRAM hits |
    |---|---|---|---|---|---|
    | 524,288 | BF16 | 120,946 | 1,453 | 61.7 | 49.9 % |
    | 524,288 | BF16 | 245,801 | 1,223 | 56.7 | 39.4 % |
    | 524,288 | BF16 | 490,122 | 918 | 45.9 | 19.5 % |
    | 524,288 | 8-bit | 3,566 / 30,556 | 1,678 / 1,555 | 69.2 / 65.3 | |
    | 524,288 | 8-bit | 490,124 | 869 | 54.9 | 35.6 % |
    | 1,048,576 | 8-bit | 787,065 | 646 | 45.2 | 17.4 % |

    (T 0, 1 rep per long cell; BF16 KV at 4K / 32K: 1,811 / 69.2 and 1,709 / 62.2.) `nano-serve.sh` now runs
    `--ctx 524288 --elastic 1`. Output quality past 120K tokens is not checked.
22. Long context, part 2 (2026-12-20). RX 7800 XT / 7700X / 64 GB, MXQ8, MTP depth 2, chunk 4096, factory paused.
    - **DSA top-k for prefill tiles.** A 490K prefill spent 33 % of its GPU time in `k_dsa_radix_topk` (one block per
      query row, 1.3 ms per 32-row tile). Prefill tiles of up to 32 rows (`NC_DSA_TOPK_ROWS`) now use the multi-block
      top-k that decode used (`NC_DSA_MULTI_ROWS=6` is the old split). Its scratch rows have a fixed stride now
      (`nc_dsa_topk_scratch_row_words(max_ctx)`): it was 2052 + the call's length, and `k_dsa_find_bin11` clears only
      the histogram it read, so a row that moved counted the last call's meta words and candidates as histogram.
      **This was a bug in `219643704` and earlier too**, for rows 1-2 of the 3-row MTP verify past 8,192 tokens: with
      the old stride about 3,500 of a verify call's 6,144 indices differ from the radix top-k in every call after the
      first (unit test, 10 calls). So the second and third token of an MTP step attended mostly to the wrong keys in
      the DSA layers. The new unit test runs calls of 1-32 rows and changing length on one scratch against the radix
      top-k (0 differ). The 120K check below found it: 8-bit vs BF16 KV KL was 0.50 from position 8,192 on.
    - **8-bit KV attention.** Rows are 256 unsigned bytes (q + 128), then the 8 fp16 block scales (272 bytes as before;
      internal format). The `k_mqa_attn_mqa16` loop converts a byte with one `v_cvt_f32_ubyte`, applies the scale once
      per key after the dot product and the offset with `sum(q)`. Warp sums and maxima use DPP `row_xmask` and
      `v_permlanex16` on RDNA instead of `ds_bpermute` (bit-identical, checked on 6.4M random warps). Attention per
      4,096-token chunk at 31K (median of 90 calls): BF16 42.5 -> 40.2 ms, 8-bit 46.9 -> 42.3 ms. What remains is
      about 8 vector instructions per key (74 vs 66 in the loop: byte conversions, which cannot dual-issue, the scale,
      the offset). No effect (reverted): fp32 scales in shared memory, a ballot mask for padded keys, a register
      prefetch of the next key tile; the kernel is compute-bound. A WMMA kernel would widen the gap (8-bit rows need
      about 3 conversion ops per V element, BF16 0.5).
    - **Expert slots** borrowed by the KV cache come evenly from the 28 MoE layers: each layer's slot pool starts on a
      VMM chunk boundary (89 slots at load, was 90), the layer with the most mapped chunks gives the next one, and the
      most recently used experts of its dropped slots move into its least recently used kept ones. VRAM hit rate at
      490K: 8-bit KV 35.6 -> 52.9 %, BF16 19.5 -> 41.9 %.
    - **Staged KV**, `--kv-vram-tokens N` (default 0, off): the K/V rows of the newest N positions (a ring; a power of
      two, at least 16,384 and 2 chunks) stay in VRAM; every row is also written to pinned host memory, allocated at
      load (all `--ctx` rows: 4.78 GiB at 1M with 8-bit KV, 9.00 GiB BF16; non-coherent on HIP, where coherent memory
      made the copies about 50 % slower; allocating during a prefill cost 7-14 s per 360 MB). The indexer keys stay in
      VRAM. A prefill chunk of >= 64 tokens copies each layer's older rows into a VRAM staging buffer on its own
      stream, one layer ahead (with `--elastic`, mapped from the expert slots for the prefill only); decode reads them
      over PCIe. Cost on short prompts about 0.5 % (the write-through).
    - The first request after a load pays a one-time stall of 0.5-1.6 s in one kernel of its first prefill chunk
      (seen in 3 profiles); time a warmed server.
    - `--ids @FILE` reads the ids from a file.

    Quality (8-bit KV, new row layout and kernel; DPP and the top-k fix do not change the arithmetic): per tap with
    forced routing on the 2,600-token prompt ALL GATES PASS (`dumps/q16`, logits KL 3.01e-4, gate 5.28e-4); rule-5
    aggregate (`dumps/q17`) mean KL 0.00222 / 0.00309, p99 0.0160 / 0.0238, top-1 98.28 / 98.24 %, long 0.00120 /
    0.00129 (floor 0.00133; the band of BF16-KV runs in decision 19 is 0.00234-0.00304; `toolcall`, 85 positions at
    perplexity 1,650, swings 0.027-0.061 between runs). At 120,898 tokens (`dumps/q17/compare120k.txt`, against BF16
    KV run 1 of `dumps/q15`): BF16 run 2 KL 0.00061, BF16 new build 0.00060, 8-bit 0.00065, 8-bit staged (32K ring)
    0.00065; top-1 99.50-99.53 %. Staged decode: greedy without MTP, 31K prompt, 16K ring, 96 tokens identical to
    unstaged (2 runs each). Unit tests ALL PASS (new: Q8_0 KV attention vs fp64 on the decoded cache, rel L2
    1.7e-3; multi-block vs radix top-k).

    Speed (T 0; `nc_speed_cells.py` on a warmed server, median of 3 at 4K / 32K / 128K, 1 run at 490K / 787K):

    | --kv, --ctx | 4K | 32K | 128K | 490K | 787K |
    |---|---|---|---|---|---|
    | BF16, 524,288 | 1,836 / 69.0 | 1,762 / 62.5 | 1,637 / 63.3 | 1,292 / 51.8 (41.9 %) | |
    | 8-bit, 524,288 | 1,823 / 64.3 | 1,750 / 64.2 | 1,625 / 64.7 | 1,286 / 52.2 (52.9 %) | |
    | 8-bit, 1,048,576 | 1,818 / 70.0 | 1,746 / 62.9 | | | 1,115 / 45.9 (32.5 %) |
    | 8-bit, 1,048,576, staged 131,072 | 1,807 / 71.0 | 1,737 / 62.8 | | 1,281 / 53.4 (56.5 %) | 1,113 / 47.5 (49.0 %) |
    | BF16, 1,048,576, staged 131,072 | | | | 1,282 / 53.4 (54.3 %) | 1,112 / 48.1 (45.4 %) |

    (prefill / decode tok/s, VRAM hit rate; before this decision 490K was 918 / 45.9 BF16 and 869 / 54.9 8-bit, 787K
    646 / 45.2; decode moves with the MTP acceptance, 45-57 % in these runs.) 490K prefill profile now (8-bit,
    `rocprofv3`, 361.8 s of GPU time): indexer scores 24.3 % (the O(n²) part), dense GEMMs 17.4 + 3.2 + 1.7 %,
    attention 13.3 %, MoE 18.0 %, GDP 8.2 %, top-k 4 %.
    Decided (2026-12-20): `nano-serve.sh` runs `--kv q8_0 --ctx 1048576` (first with `--kv-vram-tokens 131072`; dropped
    after the decode check below).
    Context sweep with the serve default (2026-12-20, one server per column, warmed, 1 run per cell; `1m` cell = 3.15M
    chars, reading on into llama.cpp `src/models/`): prefill / decode tok/s, VRAM hit rate, expert slots per MoE layer
    during the prefill (88 at load); staged / unstaged (`--kv-vram-tokens 0`): 62,874 tokens 1,691 / 62.0, 57 %, 84 |
    1,692 / 62.8, 59 %, 84; 120,945 1,619 / 60.0, 66 %, 80 | 1,628 / 63.5, 60 %, 80; 245,800 1,491 / 59.5, 63 %, 77 |
    1,498 / 62.3, 55 %, 70; 490,121 1,285 / 54.5, 57 %, 69 | 1,289 / 49.2, 53 %, 53; 787,062 1,112 / 47.9, 51 %, 60 |
    1,116 / 47.8, 30 %, 30; 986,130 1,010 / 45.5, 49 %, 54 | 1,019 / 45.8, 21 %, 15. Engine RSS 52.9 / 48.1 GiB (system
    used 56.0 / 51.1 GiB of 61); VRAM always full (15.8 GiB, the experts take what KV leaves).
    Decode check without MTP (CLI, 492,834-token prompt, 300 tokens, serve config, `NC_STEP_PROF=1`), staged 131,072 /
    unstaged: 54.07 / 54.05 tok/s; VRAM hits 79.6 / 74.8 % (with promotion); per 4,000 MoE layers wall 2.64 / 2.64 s,
    router wait (GPU behind) 1.54 / 1.45 s, CPU expert wait 0.48 / 0.61 s. Staging saves CPU-expert time and costs the
    same in GPU time (old rows read over PCIe); decode at 490K is GPU-bound. Staged KV stays an option, off by default.
23. Decode at long context (2026-12-20, commit `b503ef2b5`). RX 7800 XT / 7700X / 64 GB, MXQ8, 8-bit KV, factory
    paused. `NC_FAKE_CTX=N` (CLI, timing only) repeats the prompt's KV rows up to N and decodes from there: at 492,834
    without MTP 54.16 tok/s against 54.05 for the real prompt, so decode can be profiled without a 6-minute prefill.
    Kernel trace of that decode (`rocprofv3`, per token, without MTP): dense Q8_0 GEMVs 8.2 ms (52 % of GPU time,
    560-580 GB/s of about 624), indexer scores 1.9 ms (one read of all keys per row, 540 GB/s), GPU experts 1.6 ms,
    GPU idle 26 % (waiting for the CPU experts). Every kernel costs about 3.3 µs back to back on one stream (measured
    without the profiler; a HIP graph 2.9 µs; no ROCm setting changed it): about 750 kernels per token. In the DSA
    layers the GPU work after the router (indexer, top-k, attention, shared and GPU experts) is longer than the CPU
    experts, so the indexer is on the critical path and grows with the context.
    - The decode scorer (`k_dsa_indexer_scores_dec`, 1-15 rows) walks many keys per block with the query rows in
      registers, so an MTP verify (3 rows) reads the keys once, not 3 times. Scores bit-identical to the old kernel
      (unit test). 490K keys: 1 row 0.236 ms (unchanged), 3 rows 0.70 -> 0.34 ms. `NC_IDX_ROWS=0` switches back.
      Real 492,834-token prompt, MTP, 300 tokens: 34.60 -> 31.62 ms per MTP step (72.6 -> 76.8 tok/s).
    - `--idx-kv q8` (default bf16): indexer keys as 128 int8 + an fp32 scale per token (132 instead of 256 bytes, in
      groups of 32 tokens, `nc_idx_q8.cuh`), the query rows quantized per head the same way, exact int32 dot products
      (dp4a in decode, iu8 WMMA in prefill), so prefill and decode give the same scores (bit-exact against a host
      integer reference). Mistral serves the indexer in FP8 E4M3 (`fp8_indexer`, vLLM `indexer.py`), which is
      coarser. 490K keys: 1 row 0.236 -> 0.086 ms, 3 rows 0.349 -> 0.174 ms, prefill tiles 1.2x. Fake 490K: decode
      without MTP 54.1 -> 56.9 tok/s, MTP 31.6 -> 30.0 ms per step. Frees 1.1 KiB of VRAM per token for expert slots.
      Quality (`dumps/q18`, prompt set sha `c27a62769eaec7cb`, against the q7 fp32 reference; 2 runs q8 / 1 run bf16
      of the same build): mean KL 0.00312 / 0.00200 / 0.00213 (floor 0.00185; the band of earlier 8-bit KV runs
      0.00211-0.00309), p99 0.0206 / 0.0158 / 0.0189, top-1 98.17 / 98.28 / 98.64 %; `long` (the only segment past
      2,048 tokens, where the indexer is used) 0.00132 / 0.00134 / 0.00130 (floor 0.00133). The spread is the known
      `toolcall` swing (0.024-0.061; under 2,048 tokens, the indexer is not used there). 120,898 tokens (sha
      `f0c4973c5427b031`, against BF16-KV run 1 of `dumps/q15`): KL 0.00066, top-1 99.49 % (8-bit KV with BF16
      indexer keys 0.00065 / 99.50 %, BF16 run 2 0.00061). No per-tap check yet.
      Per tap (`dumps/q19`, forced routing, 2,600 tokens, `--kv q8_0 --idx-kv q8`; `analysis.txt` and `scripts/`):
      every tap within 1.5x the floor except blk.39 (a GDP block, no indexer): `mixer_out` rel 7.5e-2 (gate 5.1e-2),
      88 % of it at position 2,308. Same-input check: the reference's blk.39 mixer on the engine's `attn_in` is rel
      3.4e-3 (fp32) / 2.0e-3 (serve) from the engine's `mixer_out`, 4.1e-3 / 1.6e-3 at 2,308, while the reference
      moves that row by 107 % between its own input and the engine's: amplified earlier rounding, recorded. The DSA
      blocks past position 2,048 (where the indexer selects): at most 1.34x the floor (blk.22), no more than before
      2,048 (blk.7 1.36x). Forced last-position KL 4.16e-4 against a gate of 1e-4 (the floor is 3.6e-5 here, 2.6e-4 in
      q16): `final_h` there is within the floor (1.03e-2 vs 1.08e-2); the reference's LM head on the engine's
      `final_h` gives 1.17e-4 with fp32 activations and 4.23e-4 with Q8_1 activations, 1.1e-7 from the engine. So the
      excess is the Q8_0 LM head's Q8_1 activations (unchanged since MXQ8; q16 3.0e-4), not the indexer.
      Real 492,834-token prompt, serve config, 300 tokens: prefill 1,280 -> 1,328 tok/s, 31.62 -> 29.92 ms per MTP step
      (76.8 -> 80.6 tok/s; with the old scorer 34.60 ms, 72.6 tok/s).
    Decided (2026-12-20, the user chose "per-tap check, then default"): `nano-serve.sh` passes `--idx-kv q8`. The engine
    keeps bf16 as its default.
24. Upstream v0.2.36 measured against this fork (2026-12-21; `dumps/up0236`, its `COMMIT` file, scripts in
    `scripts/`). Fork `893f39aed`; upstream v0.2.36 `498e83443` (668 commits past our base, 445 in NemoChonk) and its
    hotfix `5e99cab09`, built for gfx1101 from `engine/src/nemochonk/hip` in a separate worktree. RX 7800 XT / 7700X /
    64 GB, factory paused, T 0, 256 tokens.
    - **Upstream's PR engine** (`strata-nemochonk-pr`, our MXQ8 GGUF, HTTP speed cells; `--elastic` is refused on HIP,
      so `--elastic 0`, one server per context): prefill / decode tok/s with MTP 4K 232 / 50.3, 32K 240 / 48.9,
      128K 247 / 46.0, 512K 181 / 31.1; without MTP 4K 251 / 51.5, 128K 248 / 51.3, 512K 209 / 46.5. Ours, same cells
      (decision 23 sweep): 1,830 / 70.4, 1,760 / 62.6, 1,640 / 63.7, 1,331 / 62.1.
    - **ncx** (upstream's new engine, `.strata` packs only; Ultra pack, 50.70 GB, sha256 `ee07f145…`, HF revision
      `d0bfcb0c`), `--serve` line protocol, the same id files as ours (all four share their first tokens):
      | prompt | ncx 0.1.88 (lookup drafts) | ncx 0.1.88 + DMTP5 | ours (serve default, MTP 2) |
      |---|---|---|---|
      | 3,392 | 970 / 63.2 | 972 / 61.2 | 1,815 / 80.5 |
      | 31,012 | 1,021 / 62.9 | 1,004 / 62.8 | 2,003 / 96.4 |
      | 124,128 | 973 / 67.8 | 971 / 63.4 | 2,132 / 84.2 |
      | 492,834 | 417 / 33.6 | 415 / 33.8 | 1,389 / 82.2 |
      Greedy tokens: ncx and ours agree on the first 16 tokens of 3 prompts; at 124K both diverge at token 5
      (different weights). `ncx run` (CLI) gives our engine's tokens on the 3,392 prompt.
    - **ncx 0.1.87 (the v0.2.36 release) is broken in `--serve` on this card**: the first request is right, every later
      request decodes garbage (token 0 in most positions), also with `--spec 0 --prefix-cache 0`. Upstream's
      `04fead52f` ("track pp-pool staging writes ... restore on reset/stop", engine 0.1.88) fixes it: three repeated
      requests give the right tokens. Nothing to report.
    - **Quality** (our yardstick: `quality/set.nc.ids.json`, 4,995 positions, top-64 KL against the official
      BF16+MXFP4 run). Ultra through `ncx golden --teacher-dir` with the reference's top-64 ids (`mk_teacher.py`,
      `golden2tsv.py`; a self-test with the reference's own numbers gives KL 8e-5, top-1 100 %, the bias from the
      swapped-in target id; `nc_golden.py score` on branch `nc-golden-tools` puts the displaced 64th reference token
      back from ncx's own top 64: self-test KL 0.00000, `ultra2.tsv`): **Ultra KL 0.01366, p99 0.1323, top-1 95.58 %,
      PPL 3.557** against MXQ8 0.00253 / 0.0256 / 97.80 % / 3.538 (reference 3.537; the reference TSV is our engine's
      `--score` on the official weights, not the fp32 torch reference). Ultra's README gives KLD 0.0097, top-1 98.25 % on its own set (Golden-36,
      full vocabulary), not comparable to ours. Ultra's experts are 4.02 bpw (re-quantized), MXQ8 keeps the official
      MXFP4 experts.
    - Upstream PR-engine fixes since our base that apply to us: `aa4ca3ba0` (the Gumbel sampler's uniform draw can be
      exactly 1.0 and give +inf; our serve default, T 1.0 / top-p 1.0 / no top-k, takes that path; the min_p cut limits
      it to the candidates, about candidates / 2^24 per sampled token). `545158e5b` (`--serve` without `--chunk`
      prefilled 1 token at a time; we always pass `--chunk`; its deeper turn-boundary checkpoint saves at most one user
      message of re-prefill per turn, unmeasured). `f9dc280b4` (drafts beyond one verify chunk; only at `--chunk 1`).
    - Already upstream in ncx: 2 MiB HIP VMM chunks (`ncx_elastic_hip.hpp`), AVX-512 VNNI CPU experts, RDNA3 INT8 WMMA
      experts. The DSA top-k scratch-stride bug of decision 22 was ours (`cebd7435a`), not upstream's.
    - Not upstream: a whole-model reference (upstream checks taps of blocks 0-4 against fp32 NumPy and KL between its
      own engine versions), the BF16 noise-floor gates, forced routing, the top-64 quality yardstick. ncx pins at most
      85 % of TTM's `pages_limit` (26.3 GiB here) with `cudaHostAlloc`; our engine `cudaHostRegister`s 46.2 GiB of
      malloc'd experts on the same machine (whether ncx would gain from it is not measured).
    - Upstream PRs and issues (2026-12-21, last 700 PRs / 500 issues, 123 / 170 about NemoChonk; index in
      `dumps/up0236/upstream-nemochonk-prs-issues-20261221.txt`). Duplicates of our work: the sampled-decode speedups
      (#10363, #10407, #10473, #10496, open) and a Windows HIP port of the PR engine on an RX 7800 XT (#10287, out of
      tree). Taken: #10408 (`--port` saves the expert profile on SIGTERM; confirmed here, the profile was never written
      by `systemctl stop` before). #10438 (open) skips the ReLU² zeros in the CPU `w2`: measured here with a temporary
      probe (not committed), code prompt, MXQ8: 81 % of `w2` inputs are exactly 0 in decode (84 % in prefill), but only
      5 % of 32-blocks and 0.5 % of 128-value groups (one 64-byte line of MXFP4) are all zero, so our row-major `w2`
      cannot skip them; it takes a column-major repack. Upstream requires Golden-36 KLD/top-1 for numerics PRs but has
      no tool that writes NemoChonk teacher files from the original weights: branch `nc-golden-tools` (local, from
      upstream `69332f62e`, worktree `nano-builds/up-tools`) adds the fp32 reference and `nc_golden.py`; scope issue,
      PR body and benchmark issue drafts in `dumps/up0236/` (not posted).
    - PR #10138's AVX-512 CPU experts (head `616f12d40`, `nc_cpu_mxfp4_avx512.cpp`): the K-quant kernels are
      bit-identical to its AVX2 ones, but its GGUF MXFP4 kernel sums in its own order and uses Q8_1 (int8) activations.
      Microbenchmark against our int16 kernel (2 GiB of random MXFP4 rows, 13 threads, 7700X, both kernels unmodified;
      `dumps/up0236/avx512-bench/`), GB/s ours / PR: K 4096: 1 token 60.4 / 59.0, 2 tokens 58.6 / 57.4, 3 tokens
      56.0 / 50.7; K 768: 58.4 / 56.8, 57.5 / 55.5, 55.6 / 45.7. Relative error against an fp64 dot: ours 3.7e-5, PR
      9.8e-3. Not taken. Only its MSVC guard (`|| defined(_MSC_VER)`) applies to us (Windows builds, not done).
    - #10438's sparse `w2` (column-major `w2`, skipping the ReLU² zeros), ceiling measured before building it: a
      temporary switch in a separate build (not committed) ran only the first fraction f of each CPU expert's `w2`
      row tiles (output not meaningful), MXQ8, serve config, 300 tokens, 2 runs each, `dumps/w2keep/summary.tsv`.
      Decode tok/s f = 1 / 0.24 (the sparse layout's bytes) / 0 (no `w2` at all), 3.5K prompt without MTP
      59.8, 60.2 / 61.8, 61.6 / 61.8, 61.9; faked 490K without MTP 56.8, 56.8 / 57.9, 57.9 / 57.8, 57.4. With MTP 2,
      ms per step: 3.5K 27.7, 28.1 / 27.4, 27.3 / 27.3, 27.1; 490K 30.3, 30.0 / 29.3, 29.4 / 29.1, 29.2. Per 4,000
      MoE layers (3.5K, no MTP) CPU-expert wait falls 519 -> 239 ms but router wait (GPU behind) rises 1,290 -> 1,518
      ms: the CPU experts are already hidden behind the GPU. Ceiling 2-4 %, not worth a layout change that also
      needs the GPU stream and promotions to read column-major `w2`. Not taken.
25. Full-vocabulary check against an independent implementation (2026-12-21, `dumps/fullkl/`). RX 7800 XT / 7700X /
    64 GB, factory paused, strata.service stopped. llama.cpp `80ca635e1` (CPU build, its own NemoChonk code with the DSA
    indexer) runs MXQ8 with `llama-perplexity -c 4096 -b 4096 --kl-divergence-base` on a corpus of the v1 quality
    texts + `docs/NEMOCHONK.md` + `terminal/tools/quant_quality.py` (58,363 bytes, sha256 `85bbdcc2…`; 4 windows of
    4,096 tokens, BOS first, positions 2,048-4,094 scored: 8,188 positions, every one past the indexer's 2,048).
    The engine scores the same windows (`nc_full_kl.py prompts`) with the new `--score-full` (fp16 log-softmax rows;
    the converter matches the F16C instruction on 98.8M values). `nc_full_kl.py compare` computes KL over the full
    262,144-token vocabulary with llama-perplexity's convention (REF tokens with log-prob > -16, rows as stored); on
    llama.cpp's file against itself it gives 0 and PPL 2.5693 (llama.cpp prints 2.5719 from exact logits; its file
    stores targets below its 16-nat floor too high). KL mean / p99 / top-1 / top-5, flips where REF p >= 0.9:
    - llama.cpp MXQ8 -> engine MXQ8 (`--promote 0`, BF16 KV): 0.00205 / 0.0254 / 98.56 % / 100.00 %, 0 of 5,164;
    - engine official weights -> llama.cpp MXQ8: 0.00207 / 0.0250 / 98.53 % / 99.99 %, 0 of 5,168;
    - engine official -> engine MXQ8: 0.00193 / 0.0239 / 98.45 % / 100.00 %, 0;
    - engine official -> engine MXQ8 serve config (8-bit KV and indexer keys, promotion): 0.00193 / 0.0240 / 98.47 %;
    - engine MXQ8 -> engine MXQ8 serve config: 0.00151 / 0.0183 / 98.73 %, 0.
    PPL: llama.cpp 2.5693, engine MXQ8 2.5707, official 2.5722. Two implementations on the same weights differ by about
    what KV precision and placement change inside this engine, and by about the BF16 rounding floor of M2 (0.00192
    against fp32). The official-weights row goes through the engine's safetensors loader, not the GGUF, so a GGUF
    conversion error shared by both engines would show there. Still open: Golden-36 (not published), vLLM itself,
    MTP parity, and Ultra at full vocabulary (`ncx golden` keeps only 64 tokens per position).
26. **The ncx engine is the default for Nano** (2026-12-23, the user's decision after using it in pi). Upstream's `.strata` engine
    with RDNA3 work on branch `nano/ncx-fast` (`49a14c527`, 12 commits, pushed to `origin` on 2026-12-23), served by `serve.server` from
    `strata.service`; how to run it is in CLAUDE.md. This fork's engine stays as the alternative and the numerics reference.
    RX 7800 XT / 7700X / 64 GB, factory paused; scripts and raw results in `nano-builds/ncxfast-bench`.
    - **Speed**, both on MXQ8 weights at `--ctx 1048576`, prefill / decode tok/s, ncx against this fork: 10 prompts T 0
      1,938 / 94.8 and 1,888 / 97.0 against 1,755 / 83.9 and 1,749 / 82.1; T 1 1,931 / 84.7 against 1,756 / 71.8; 124K
      tokens 1,881 / 96.5 against 1,651 / 86.6; 8 follow-up turns 17.2 against 19.7 s. ncx is 3-4 % slower on a
      1,300-token prompt, and decodes slower over the first few tokens (71-73 against 82 tok/s for 8 tokens).
    - **Quality**, KL / top-1, ncx against this fork: 2,785 positions against the fp32 reference 0.0035 / 98.1 % against
      0.0030 / 98.6 % (`a.lines.txt`, sha256 `74e85123…`); 8,188 positions against the official weights 0.0023 / 97.4-97.7 %
      against 0.0018 / 97.7 %; 16,382 positions 0.0015 / 99.49 % against 0.0012 / 99.53 %. The last two references were made
      by this fork's engine, which favours it slightly.
    - **The pack matters:** with Ultra ncx has KL 0.0102 / 0.0222 / 0.0059 on the same sets. Ultra's `shared_experts.w2`
      differs from the official weights by 1.0-7.6 % in all 28 layers (plain re-quantization: 0.6 %).
    - **Not checked:** the per-tap gates of CLAUDE.md on ncx (the numbers above are aggregates), the factory on ncx, 493K tokens with the MXQ8 pack (Ultra: 1,490 against 1,326 tok/s
      prefill). Two prompts in one speed run stalled for about 0.6 s; four more runs did not show it.
    - **`tools/check` on `49a14c527`** (2026-12-23, `nano-builds/check-ncxfast`, gfx1101): no failure that the same check on the
      upstream base `dcdffb052` (`check-wt-base`) does not have. hip-compile, the host steps and app-gate pass; cmake-cpu, docs,
      snapshot, py-tests and py-tools fail only in tests that fail on the base too; py-serve passes its tests and then hangs
      until the 30-minute limit, as on the base. Not run: CUDA, Metal, py-optional (no torch in the venv). On a fresh HIP build of
      the commit `nc_unit_test`, `ncx_cpu_expert_test` (MXQ8 pack) and `strata-nemochonk vmmtest` pass.
27. **The ncx work is rebased on upstream main `64056e7d7`** (v0.2.42, 255 commits; 2026-12-25): branch `nano/ncx-fast` (`999751014`, 14 commits,
    force-pushed to `origin` with the user's OK; the old `49a14c527` is the local branch `nano/ncx-fast-pre1224`), worktree `nano-builds/wt-ncxfast-1224`, build `nano-builds/build-ncxfast-1224` (`-DNC_HIP_ARCH=gfx1101`; the `hip/` project ignores
    `CMAKE_HIP_ARCHITECTURES` and then builds ten architectures, over 10 minutes instead of 71 s). `strata.service` runs it since 2026-12-25.
    - **No speed was lost.** Same prompts and settings (MXQ8, `--ctx 1048576`), old against rebased, prefill / decode tok/s: 10 prompts T 0 1,886 / 92.1
      against 1,931 / 99.9; 9 prompts T 1 1,879 / 81.5 against 1,858 / 88.2; 124K tokens 1,899 / 99.1 against 1,901 / 109.0; 493K tokens 1,483 / 83.7
      against 1,478 / 82.3; 8 follow-up turns 17.1 against 17.3 s. Two alternating prefill runs of 18 prompts: within 0.3 % from 1K tokens, 1 % at 600.
      One run each otherwise; the generated texts differ, so decode is "no slower", not a gain (time per verify step 26.8 against 26.4 ms and 25.5 against
      24.7 ms). Scripts and logs: `ncxfast-bench/ab.sh`, `cyc.py`, `chat_e2e.sh`, `hh-r-*.err`.
    - **Same numbers.** Scoring with `NCX_PP_CPU=0`: 8,188 positions byte-identical (prompts sha256 `a9d82bb6`); 2,785 positions (`f4f7c9f1`) identical in 9 of
      10 prompts. The 8-token prompt runs as a decode step, whose missing experts go to the CPU, and the rebased build gets 2,989 instead of 2,991 slots;
      with `NCX_CPU_EXPERTS=0` all ten are identical. KL / top-1 0.0029 / 98.1 % and 0.0027 / 97.1 % for both.
    - **Replaced by upstream's version:** the CPU expert timing (#10876), sampled drafting (#11111; ours only turns it on for RDNA3, `acfg.spec_sampled`), the
      host sampler (now a GPU filter), the KV growth check (`KvArena::bytes_needed`). New: serve keeps a checkpoint in front of trailing thinking tokens.
    - **Checks** (`nano-builds/check-1224`): `nc_unit_test` (needed a one-line build fix, upstream's HIP project did not compile it), `ncx_cpu_expert_test` and
      `vmmtest` pass; `tools/check` has no failure that clean `64056e7d7` or the earlier base does not have; py-serve shard 2/2 still hangs to its limit.
      Not run: CUDA, Metal, py-optional. pi fixed a small bug through `strata.service` on
      this build. Not checked: the per-tap gates, the factory.
