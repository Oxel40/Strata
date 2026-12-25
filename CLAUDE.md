# CLAUDE.md

Read [AGENTS.md](AGENTS.md) and [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md) first. This file adds what is
specific to this fork and this machine. Current work: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), see
[PLAN.md](PLAN.md).

## This machine

| Part | What |
|---|---|
| CPU | AMD Ryzen 7 7700X, 8 cores / 16 threads, Zen 4 (AVX2, AVX-512 incl. BF16) |
| RAM | 64 GB DDR5 |
| GPU | AMD Radeon RX 7800 XT, 16 GB, RDNA3, **gfx1101**, wave32 |
| Disk | `/` Samsung 870 EVO SATA SSD (about 0.5 GB/s), 105 GB free on 2026-12-18. Model files go on the Kingston NVMe, see below |
| OS / ROCm | Arch Linux, ROCm 10.2.0 in `/opt/rocm` (`hipcc`, `rocminfo`), cmake, ninja, Node, torch 2.15 |

- There is no NVIDIA card here. `cuda-compile` reports "not run". Do not claim CUDA results.
- Build every HIP target for `gfx1101`. Upstream presets and PRs often list only `gfx1100;gfx1201`.
- **The 7700X's iGPU is visible to HIP as device 1** (512 MB, not in the build's targets). Run GPU programs and tests with
  `HIP_VISIBLE_DEVICES=0`. Without it, nc_unit_test runs its peer test against the iGPU and fails.
- 64 GB RAM is the hard limit: experts in RAM + dense copy + OS must fit. Check `free -g` before a big run.
- **RAM is usually taken by the user's software factory** (`~/factory`). It uses a Strata server
  (`~/Documents/gits/Strata/source/terminal`, `strata.py serve --profile strata-iq3_s.json`, listening on
  `0.0.0.0:8080`). The server loads Qwen3.8-Flash-Next IQ3_S into an engine process (about 51 GB) on demand.
  - Pause: `~/factory/factory/pause.sh`. It waits for the running agent to stop (up to `PAUSE_ACK_S`), then POSTs
    `http://127.0.0.1:8080/unload?wait=1`, and the engine exits. It prints `paused (...); Strata is unloaded` when
    done. The pause holds across loop restarts.
  - Resume: `~/factory/factory/resume.sh`. The loop continues within 5 s and reloads the model on its first
    request (about 95 s).
  - State: `~/.local/state/factory/pause` (pause requested), `paused` (acknowledged), log in `factory.log`.
  - Rules: check with `free -g` that the RAM is actually free before a full-model run. **Never send a request to
    port 8080**: any request reloads the 51 GB model. Use another port for our servers (e.g. 8091). If the factory
    was already paused by the user when we started, leave it paused, and ask before running `resume.sh`. Do not kill
    the server or the engine, and do not stop anything else you did not start.
  - The user said (2026-12-18) that for now it is fine to pause the factory and use the whole machine.
- **Since 2026-12-23 the ncx engine is the default for Nano (the user's decision, PLAN.md decision 26).** `strata.service`
  (systemd user unit, disabled at boot) runs `serve.server` with ncx and the MXQ8 pack on 127.0.0.1:8091 (no API key, so
  loopback only), from the worktree `nano-builds/wt-ncxfast-1224` (branch `nano/ncx-fast`) and the binary in
  `nano-builds/build-ncxfast-1224`: stop the service before you rebuild that binary or switch that worktree. Its settings are
  in `nano-builds/ncx-serve/ncx-mxq8-1224.json`; see "Run Nano" below.
  - It holds about 48 GB of RAM. `systemctl --user stop strata.service` frees it for engine experiments (start it again
    after), or `POST /unload?wait=1` with `Content-Type: application/json`; the next request loads it again (about 23 s).
    The factory's `pause.sh` sends that request.
  - The factory runs on Nano since 2026-12-20 (A/B test against Qwen). `~/.config/factory/env` has a marked block that sets
    the four factory roles to `nano/qs-MXQ8.gguf` (pi provider `nano` in `~/.pi/agent/models.json`; ncx answers to that name
    through an alias), `STRATA_URL` to 8091 and `AGENT_MEMORY_MAX=8G`. Nothing listens on 8080 (the homelab's Hermes has no
    model during the test).
  - Switch back, in `~/.config/systemd/user/`: copy `strata.service.ncx-pre1224-20261225` (ncx before the rebase of 2026-12-25, branch
    `nano/ncx-fast-pre1224`), `strata.service.nano-fork-20261223` (this fork's engine, same port) or
    `strata.service.qwen-20261220` (Qwen on 8080; also delete the block in the factory's env) over `strata.service`, then
    `systemctl --user daemon-reload` and restart.
- **Model files** (checkpoint 63.3 GB, quants about 38 GB, dumps) go in **one new folder on the Kingston NVMe**:
  `/run/media/erik/7092D9D692D9A0C0/strata-nano/`. That partition is the **Windows install** (NTFS, mounted with
  ntfs3; it holds `hiberfil.sys` and `pagefile.sys`). Only create and change files inside `strata-nano/`. Never
  touch, move or delete anything else there. If the mount is read-only or missing (for example after Windows
  hibernated or used Fast Startup), stop and tell the user. Do not force a mount or run `ntfsfix`. Check
  `df -h` before a download.
- `/mnt/Small SSD` (Kingston 120 GB, 25 GB free) and the HDDs are not for model files.

## Repo layout (differs from AGENTS.md)

AGENTS.md says `src/`, `include/`, `serve/`, `strata.py`. In this checkout they are under `engine/`
(`engine/src`, `engine/include/strata`, `engine/metal`, `engine/sycl`) and `terminal/` (`terminal/serve`,
`terminal/strata.py`, `terminal/strata_cli`, `terminal/strata_control`, `terminal/setup.py`).

Remotes: `origin` = Oxel40/Strata (this fork), `upstream` = Niko1221/Strata. Work branch: `nano/base`.
Commit locally without signing while iterating (the user asked; signing goes through 1Password, which is often not
reachable): `git -c commit.gpgsign=false commit ...`. Do not change git config. Push only when asked.

Build trees, the test venv and logs live outside the repo in `/home/erik/Documents/gits/Strata/nano-builds/`.

## Build

```sh
# The full pre-merge check (what GitHub's "Checks" runs). Run this, not only the folder you changed.
python tools/check                      # all steps
python tools/check --list               # the steps
python tools/check --only cmake-cpu,py-tools
STRATA_CHECK_HIP_ARCHS=gfx1101 python tools/check --only hip-compile    # the main engine for this card

# CPU engine + CTest (no GPU, no model): preset cpu-check in engine/CMakePresets.json
cmake --preset cpu-check -S engine -B build-cpu && cmake --build build-cpu -j16 && ctest --test-dir build-cpu --output-on-failure

# Main engine (Qwen) for this card (docs/AMD_HIP.md)
cmake -S engine -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build build-hip --target strata -j16
```

The NemoChonk engine (`engine/src/nemochonk`, from upstream PR #10138 plus the HIP option from #10173) is a standalone
CMake project. Checked on 2026-12-18 (M0): it builds, and `ALL UNIT TESTS: PASS` on the 7800 XT.

```sh
B=/home/erik/Documents/gits/Strata/nano-builds
cmake -S engine/src/nemochonk -B $B/build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101
ninja -C $B/build-nc -j16 strata-nemochonk nc_unit_test
HIP_VISIBLE_DEVICES=0 $B/build-nc/nc_unit_test          # last line: ALL UNIT TESTS: PASS
```

HIP caveat: HIP reports compute capability 11.x on RDNA3, so any `sm_version >= 80` check in NemoChonk host code passes
there. A path behind such a check must also work on HIP, or be gated with `NC_HAVE_MXFP4_TC` / `STRATA_USE_HIP`.
`k_mxfp4_*_tc_grouped` was such a path; it was fixed in M0.

## Test

The system Python lacks the Terminal's packages. Use the venv
(`/home/erik/Documents/gits/Strata/nano-builds/venv`, from `terminal/requirements.txt` + `requirements-dev.txt`) to
run `tools/check` and pytest. Tests that make git commits in temporary repos fail under your global 1Password signing.
For them, set `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=commit.gpgsign GIT_CONFIG_VALUE_0=false` (environment only).

**Known failures on this machine, also on `main` eb6613fa6** (checked 2026-12-18, not caused by this work):
`test_config_snapshot` (6 cases: r9700_linux / strix_halo_win), `test_setup_amd` (3: the real /opt/rocm and gfx1101 are
seen), `test_archive_gaps` (1), `test_connections` (1, message text), `test_qwen4_mtp_key_repair` (1),
`test_telemetry_adl` (1). A failure outside this list is new.

**`tools/check` py-tests talks to the factory's server.** `Runner.engine_alive()` (`strata_cli/launch/runner.py`) sends a
real `GET http://127.0.0.1:8080/health`, and `test_tui3.SaveWaitsForRestartAnswer` and `test_tui_stress_launch.SecondLaunchTests`
do not mock it. With the factory paused, `/health` says `loaded: false`, and 3 of those tests fail (found 2026-12-18; the
model was not reloaded, RAM stayed free). They depend on the factory's state, not on our code. Fixing the tests
(mock `engine_alive`) is an upstream change; ask first.

```sh
V=/home/erik/Documents/gits/Strata/nano-builds/venv/bin/python
$V tools/check --jobs 16                          # whole check with the venv (STRATA_CHECK_HIP_ARCHS=gfx1101 for hip-compile)
$V -m pytest terminal/tests/terminal              # Terminal and Control tests (AGENTS.md)
python tools/check --only py-tests,py-serve,py-tools
python terminal/tools/test_setup_<name>.py        # setup tests, no GPU, no downloads
(cd app/host && npm test)                         # the app's UI tests
python -m pytest terminal/tests/test_setup_nemochonk.py   # after M0 (file comes with #10138)
```

NemoChonk parity tools (M1). Model files and dumps live in `strata-nano/` on the NVMe (`N` below).

```sh
N=/run/media/erik/7092D9D692D9A0C0/strata-nano; B=/home/erik/Documents/gits/Strata/nano-builds
# fp32 reference (torch, CPU; system python has torch). --rounding serve = BF16 where vLLM rounds; --no-qscale = like llama.cpp
python3 terminal/ref/nemochonk_ref.py --model $N/official --tokens 1,2599,9056 --out $N/dumps/x/ref --gen 4
# engine taps and tensor table; --expert-profile off, or the engine writes nemochonk.eprof into the model dir
HIP_VISIBLE_DEVICES=0 $B/build-nc/strata-nemochonk --model $N/official --ids 1,2599,9056 --gen 4 \
  --expert-profile off --dump-taps $N/dumps/x/eng --tensor-table $N/dumps/x/tensors.tsv
python3 terminal/tools/nc_compare.py $N/dumps/x/ref $N/dumps/x/eng       # exit 0 pass, 1 gate failed, 2 bad input
python3 terminal/tools/nc_tiny_model.py $N/tiny-a --tekken $N/official/tekken.json   # tiny M-*EME model
# llama.cpp 80ca635e1 (CPU build in $B/llama.cpp/build-cpu; converter venv $B/venv-llama) and its tap writer
$B/venv-llama/bin/python $B/llama.cpp/convert_hf_to_gguf.py --mistral-format --outtype bf16 --outfile $N/tiny-a-gguf/tiny-a-bf16.gguf $N/tiny-a
$B/llamacpp_ids $N/tiny-a-gguf/tiny-a-bf16.gguf 1,17,256 $N/dumps/x/llama 8        # built from terminal/ref/llamacpp_ids.cpp
# full-vocabulary check against llama.cpp on the real model (PLAN.md decision 25; stop strata.service first, ~12 min)
$B/llama.cpp/build-cpu/bin/llama-perplexity -m $N/quant/qs-MXQ8.gguf -f corpus.txt -c 4096 -b 4096 -ub 512 -t 8 --kl-divergence-base llama.kld
python3 terminal/tools/nc_full_kl.py prompts llama.kld windows.txt          # the same windows, BOS first
HIP_VISIBLE_DEVICES=0 $B/build-nc/strata-nemochonk --model $N/quant/qs-MXQ8.gguf --promote 0 --expert-profile off \
  --ctx 8192 --score windows.txt eng.tsv --score-full eng.tsv.lp16           # 8.6 GB of fp16 rows for 4 x 4096 tokens
python3 terminal/tools/nc_full_kl.py compare llama.kld eng.tsv              # full-vocabulary KL, top-1/5, flips, PPL
```

## Run Nano on this machine: ncx, the default (decided 2026-12-23, PLAN.md decision 26)

```sh
N=/run/media/erik/7092D9D692D9A0C0/strata-nano; B=/home/erik/Documents/gits/Strata/nano-builds
systemctl --user start strata.service                # the default server, 127.0.0.1:8091
(cd $B/wt-ncxfast-1224/terminal && HIP_VISIBLE_DEVICES=0 $B/venv/bin/python -m serve.server --engine strata \
  --config $B/ncx-serve/ncx-mxq8-1224.json --host 127.0.0.1 --port 8091)          # the same by hand
# rebuild the pack: Ultra gives the layout, priors and golden vectors, the official checkpoint every weight that is replaced
python3 $B/wt-ncxfast-1224/engine/src/nemochonk/ncx/tools/mk_mxfp4_pack.py $N/packs/NemoChonk-Nano-95B-A7B-Ultra.strata \
  $N/official $N/packs/NEW.strata                    # 53.3 GB, a few minutes, verifies what it wrote
```

- Build it with `-DNC_HIP_ARCH=gfx1101` from `engine/src/nemochonk/hip` (71 s). That project ignores `CMAKE_HIP_ARCHITECTURES` and
  then builds ten architectures (over 10 minutes).
- ncx has no HTTP server: `serve.server` starts it and talks to it over a line protocol. Engine log: `ncx-serve/engine.log`.
- **Keep `user_args` in the config** (`--dmtp5 FILE --ram-gib -1 --vram-gib 0`: drafting on, the engine's own memory limits).
  Without it the server drops the drafter on this card and sizes the pinned RAM for Ultra (42.17 GiB; MXQ8's experts are
  44.62 GiB).
- The weights are `packs/NemoChonk-Nano-95B-A7B-MXQ8.strata`: the official MXFP4 experts, 8-bit non-expert weights rebuilt from
  the official checkpoint. Do not use Ultra for comparisons: its non-expert weights differ from the official ones.
- The packs have no tokenizer. `ncx-serve/tokenizer` was made from `official/tekken.json` with `convert_tekken` in
  `terminal/tools/nemochonk_tokenizer.py`.
- `NCX_PP_CPU=0` makes scoring runs (`strata-nemochonk golden`) deterministic.

## Run Nano with this fork's engine (the default until 2026-12-23, PLAN.md decisions 15, 16, 18, 19, 20)

Still used as the reference for the tap checks and `--score`. "Default" and "serve default" in this section mean this engine.

```sh
N=/run/media/erik/7092D9D692D9A0C0/strata-nano; B=/home/erik/Documents/gits/Strata/nano-builds
HIP_VISIBLE_DEVICES=0 $B/build-nc/strata-nemochonk --model $N/quant/qs-MXQ8.gguf \
  --mtp-dir $N/official --mtp-depth 2 --chunk 4096 --mtp-draft-vocab 32768 --mtp-draft-ids $N/quant/draft-ids.txt \
  --port 8091 --host 127.0.0.1 --ctx 1048576 --elastic 1 --kv q8_0 --idx-kv q8 \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --reasoning high --gen 32768
```

- The last line sets the server's defaults for requests that leave a field out: Mistral's recommended sampling (model
  card: temperature 1.0, top-p 1.0, min-p 0.005, `reasoning_effort` set explicitly, `high` being the model's default)
  and a 32,768-token default for `max_tokens`. Without it the engine uses temperature 0, reasoning `low` and 2,048
  tokens. Clients that send none of these (pi) get these defaults; the speed cells send their own temperature.

- The default weights are **MXQ8** (53.39 GB): the official MXFP4 experts untouched and every non-expert matrix Q8_0
  (the recipe of Unsloth's UD-Q4_K_XL). C1 (`qs-C1-3.60.gguf`, Q3_K experts) is smaller and about 10 % faster, with
  12x the KL.
- OpenAI-style `/v1/chat/completions` (reasoning, tool calls, streaming) and `/health`. Never use port 8080 (the
  factory's server). `nano-builds/nano-serve.sh LOG` starts this (`NANO_MODEL=` for other weights) and
  `nano-stop.sh` stops it; `terminal/tools/nc_speed_cells.py --port 8091` runs the factory's speed cells against it.
- `--promote 3` (dynamic expert promotion) is the default. The engine reads and updates the expert profile
  `<model>.eprof`, seeded from the calibration profile `quant/calib.eprof` (C1's `.eprof.seed` is a copy).
- Load (with MTP, `--chunk 4096`): 5.37 GiB dense, 1.25 GiB KV + scratch, 0.10 GiB draft head, 7.85 GiB experts in
  VRAM (87 of 512 per MoE layer; 97 at `--chunk 2048` without the draft head), 46.2 GiB of experts in RAM, pinned at load for the expert stream. Check `free -g`
  first: it does not fit next to the factory's model. `--chunk 4096` is about 7 % faster on long prompts than 2048 (each
  streamed expert serves twice the tokens) and costs 9 slots; `nano-serve.sh` passes it.
- Rebuild MXQ8: `SRC=$N/official-gguf/nano-mxfp4-bf16-qs.gguf nano-builds/q-make.sh qs-MXQ8
  nano-builds/q-experts-mxfp4-args.sh nano-builds/q-dense-q8-args.sh` (about 70 s, then it scores the result). C1:
  the same with `quant/allocc1-3.60.sh` as the expert arguments.
- Cold experts are split between the CPU and the PCIe stream to the GPU: prefill chunks of >= 32 tokens
  (`--stream-experts`; CPU cost per row `--stream-cpu-us` 40, `--stream-cpu-long-us` 20 from 1024 tokens) and decode /
  MTP-verify steps (`--stream-decode-us` 50). `NC_STEP_PROF=1` prints the host's router wait (GPU behind) vs
  CPU-expert wait. Since decision 23 decode is mostly GPU-bound: with no CPU `w2` work at all it is only 2-4 % faster
  (PLAN.md decision 24), so a sparse `w2` (#10438) is not worth it here. 13 CPU threads (auto) measured best; 15 is much slower. On AVX-512
  VNNI CPUs the CPU experts use int16 activations (`nc_cpu_mxfp4_avx512.cpp`, 52-61 GB/s vs 41-49 for the fp32 AVX2
  kernel; `NC_CPU_Q16=0` switches back).
- MTP drafts read a 32,768-row head gathered from the output matrix (`--mtp-draft-vocab`): a seed of 16,384 frequent
  ids (`quant/draft-ids.txt`, made by `terminal/tools/nc_draft_vocab.py` from `calib/calib.txt` and this repo, no
  llama.cpp files, because the speed cells use llama.cpp's source) plus every token of the prompts and outputs. About
  6 % more MTP steps/s. The verify reads the full matrix, so it changes only which tokens are proposed. Greedy MTP output
  is not bit-reproducible between runs anyway (two runs with the same settings differ after about 60 words).
- gfx11 matrix-core paths: grouped experts (`NC_WMMA_MOE=0` / `NC_WMMA_MXFP4=0`), the DSA indexer prefill scores
  (`NC_WMMA_IDX=0`). Other switches for A/B: `NC_GEMM_PAD=0` (padded prefill GEMMs), `NC_GDP_SCAN=0` (GDP scan
  kernel), `NC_MOE_INTER_TASKS=N` (rows per MXFP4 expert launch, default 8192), `NC_DSA_MULTI_ROWS=N` (rows up to
  which the DSA top-k uses the multi-block kernel; default 32, 6 was the old split), `NC_ELASTIC_LOG=1` (prints the
  slots per layer as the KV cache grows), `NC_STAGE_RING_MIN=N` (a smaller staged ring, for tests on short prompts).
- Long context: `--elastic 1` maps the KV cache as the context grows and takes the VRAM from the expert slots, evenly
  from the 28 MoE layers (back on reset), so a large `--ctx` costs nothing until it is used (89 slots per MoE layer at
  load). KV is 11.25 KiB per token with BF16, 7.0 KiB with `--kv q8_0` (8-bit K/V; the indexer keys stay BF16). BF16
  KV fills the card at about 720K tokens, 8-bit at about 1M.
- 8-bit KV at 1M context is the default of `nano-serve.sh` (decision 22). Staged KV gave no speed: at 490K without
  MTP decode is 54.1 tok/s either way (fewer CPU-expert waits, but the GPU reads old rows over PCIe), so it is off.
- Staged KV, `--kv-vram-tokens N` (off in the engine by default): the K/V rows of the newest N positions stay in VRAM, all rows are
  also in pinned RAM (allocated at load: 4.78 GiB at `--ctx 1048576` with 8-bit KV, 9.00 GiB with BF16; count it in
  `free -g`). A prefill copies the older rows in per chunk, decode reads them over PCIe. It frees VRAM for expert
  slots at long context and lets BF16 KV go past 720K.
- Measured (T 0, PLAN.md decision 22), prefill / decode tok/s: 4K 1,836 / 69, 32K 1,762 / 62, 128K 1,637 / 63,
  490K 1,292 / 52 (BF16 KV). 8-bit KV is 0.5-1.4 % slower in prefill (its attention loop converts bytes and applies
  scales), decode the same. 787K tokens with staged KV (`--ctx 1048576 --kv-vram-tokens 131072`): 1,113 / 47.5
  (8-bit), 1,112 / 48.1 (BF16). The first request after a load pays a one-time stall of 0.5-1.6 s in its first
  prefill chunk: warm up before timing.
- Long prompts on the CLI: `--ids @FILE` reads the ids from a file (an argv string is limited to 128 KiB).
- Decode at long context (PLAN.md decision 23): `NC_FAKE_CTX=N` (CLI, timing only) repeats the prompt's KV rows up to
  N and decodes from there, so a 490K decode can be profiled without its 6-minute prefill. The MTP verify scores its
  rows in one pass over the indexer keys (`NC_IDX_ROWS=0`: the old one-row scorer). `--idx-kv q8` (the serve default,
  `nano-serve.sh`; the engine's default is bf16) stores the indexer keys in 8 bits (132 instead of 256 bytes per
  token). Real 492,834-token prompt, serve config: 34.6 -> 31.6 (multi-row) -> 29.9 ms per MTP step (8-bit keys),
  prefill 1,280 -> 1,328 tok/s. Quality: `dumps/q18` (aggregate, 120K), `dumps/q19` (per tap, `analysis.txt`).
- The forced per-tap check's last-position KL includes the LM head's Q8_1 activations (the Q8_0 GEMV quantizes
  `final_h` to 8 bits): 3-4e-4 on the 2,600-token prompt, against a serve floor that can be as low as 4e-5. The
  reference's `--act-q8` gives the same head (`dumps/q19/analysis.txt`: KL 1.1e-7 to the engine).
- **Dumps of the long prompt (2,600 tokens) are about 13 GB per directory** (engine and each reference): about 41 GB for
  one forced-routing check. Check `df -h` first (the partition filled up on 2026-12-19) and delete the raw taps after
  the compare, keeping `compare.txt` and the logs.
- Placement may change logits within the BF16 floor (decision 15); compare quality with `--promote 0`.
- One quality run varies by about +-0.0002 mean KL and +-0.25 % top-1 (atomic accumulation order, CPU/GPU split).

## Rule: every model change is checked against reference dumps, layer by layer

A change to anything that touches model numerics needs this check: weight loading, a kernel, a quant, the router,
attention, the expert cache, a HIP port, a default. "The output looks fine" does not count as a check.

1. **Reference.** The fp32 reference (`terminal/ref/nemochonk_ref.py`, PLAN.md M1) on the same weights dumps named
   tensors (taps) for a fixed prompt set. Taps: `embd`; per layer `attn_in` (after stream read + norm),
   `mixer_out`, `streams` (after write), `ffn_in`, `moe_in` (shortcut read), `router_logits`, `topk_ids`,
   `topk_w`, `routed_out`, `shared_out`, `ffn_out`; then `final_h`, `logits`, `tokens`, `greedy`. The full list and
   the file format (`nc-taps-1`) are in `terminal/ref/nc_taps.py`. The tap names follow llama.cpp's `cb()` names where
   one exists. The engine writes the same taps with `strata-nemochonk --dump-taps DIR` (first prefill only).
2. **Compare** with `terminal/tools/nc_compare.py ref_dir engine_dir`, which prints one row per tap per layer and
   names the **first** layer that fails. Fix that layer first. Later layers inherit its error.
3. **Gates, same weights** (engine vs reference). *Tiny model and kernels:* cosine >= 0.9999 and relative L2 <= 1e-2
   at every tap; `topk_ids` identical except where the 10th and 11th scores are within 1e-4; last-position KL <= 1e-4;
   greedy tokens identical for 64 tokens on every prompt (a near-tie flip is reported, not hidden).
   *Real model* (decided 2026-12-18): Mistral's own BF16 path already fails those gates against fp32 over 40 blocks.
   So the real model is gated against the **BF16 noise floor**: the fp32 reference is the reference, and the serve-mode
   reference (`--rounding serve`) is the floor (`nc_compare.py REF TEST --floor SERVE`). Per tap, the engine's error
   must be at most 1.5x the floor's. A router flip is allowed where the floor also flips, or where the measured
   router-key error explains it. Last-position KL must be <= max(1e-4, 2x the floor's). Greedy may diverge only at a
   step whose top-2 gap in the reference is a near-tie. Per-tap tables use **forced routing**: both references run with
   `--force-routing ENGINE_DUMP`, so one flip does not spread into every later tap. Greedy and KL come from the
   unforced fp32 run.
   *Aggregate gate* (decided 2026-12-19, after M2): the deciding numbers are over **every prompt position** of the
   prompt set. The engine's `--score` against the reference's `--score-out` (`nc_quality.py compare REF_FP32.tsv
   ENGINE.tsv SERVE.tsv`) must have mean KL and KL p99 at most the floor's, and top-1 at least the floor's. The
   per-prompt rows above are still reported. An isolated per-prompt miss counts as a failure only if a same-input
   check (the reference's mixer or FFN run on the engine's own input tap for that block) shows the block's own error
   above the BF16 level. Otherwise it is rounding from earlier blocks that the block amplifies, and it is recorded as
   such.
4. **Prompt set** includes one prompt over 2,048 tokens. Below that, the DSA indexer is never used
   (`n_kv <= topk`), so a short-prompt pass says nothing about it.
5. **Quantized weights** get two checks. The engine must match the reference run on the same quantized weights
   (the gates in 3). Quality is measured separately against the BF16+MXFP4 reference (KL and top-1 agreement on a
   fixed text set). Report both numbers.
6. **The 104 `qscale_weight` linears** (MQA, indexer q_b, dense FFN, shared expert, MTP) are E4M3-rounded at load,
   as in Mistral's serving path, in both the reference and the engine (decided 2026-12-18). llama.cpp keeps raw BF16,
   so when comparing against llama.cpp, expect a small difference in these tensors.
7. **Record** with every result: the commit, the dump directory, the prompt set's hash and the machine. No numbers you
   did not produce. A finding from reading code is marked "unconfirmed static analysis".
