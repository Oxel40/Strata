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

### 1.7 Fit estimate (arithmetic, not measured)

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
| `4fdda6b20` | Merge #10138 at `9213f4f3b` (the PR head that day; newer than `baf8bbfc0`) |
| `ddeb75059` | #10173's `ea5170824` (author carrotciallo); conflict in `nc_kernels.cu` includes, both sides kept |
| `42cd34979` | gfx1101 in NemoChonk's default HIP target list |
| `9516ada3d` | HIP compile fixes for code #10138 added after #10173's base: `--elastic` VMM through HIP's VMM API, IQ `__constant__` tables under `__HIPCC__` |
| `664d54f20` | **Correctness fix:** HIP reports CC 11.x, so `sm_version >= 80` selected the CUDA-only MXFP4 tensor-core experts (bodies compiled out on HIP, 64-token groups the fallback cannot take). MXFP4 expert prefill at T >= 32 computed nothing on HIP; the unit test showed `cos=0.0000000`. Gated with `NC_HAVE_MXFP4_TC` |
| `a4c336195` | Settings register entry `STRATA_TEST_MMPROJ` (read by `nc_unit_test`) |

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

### M3: Greedy decode

- 64–512 token greedy runs on the same prompts, token-identical to the reference (near-tie flips listed). Check
  `--serve` and the HTTP server: chat template, `[THINK]`, `[TOOL_CALLS]`/`[ARGS]` (the bugs from #10138's reviews
  as regression tests).
- First speed baseline on this machine with the `--mtp 0` defaults: prefill and decode at 512 / 4K / 32K, VRAM and
  RAM, hit rate. Follow docs/BENCHMARK_PROTOCOL.md.
- **Testable without the full model:** greedy decode on the tiny model, compared with llama.cpp; the serve and
  parser tests (Python, no GPU).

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

### M5: MTP

- Load the MTP layer (from the official checkpoint, or ggml-org's separate GGUF). Check the MTP taps against the
  reference. Check that MTP on and off give identical greedy output. Test rollback (3 GDP updates per token) at
  every acceptance length.
- Measure acceptance and decode at depth 1–3. With heavy offload, MTP verify batches touch more cold experts, and
  cobra91 measured MTP *slower* at 50 % VRAM experts (#10138). Turn it on by default only if it is faster here.
- **Testable without the full model:** the rollback and acceptance logic on the tiny model with an MTP layer
  (llama.cpp #35025 checked partial rollback against a direct decode the same way: max logit difference 4.8e-6).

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
