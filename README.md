# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on 2× NVIDIA DGX Spark

High-throughput, quality-verified serving recipe for **Mistral 5 Nano** ([`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) or official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) on **2× NVIDIA DGX Spark** (GB10 `sm_121a`, 121 GiB UMA each, dual-rail 200GbE ConnectX-7 RoCEv2), served as **`mistral-5-nano`** with **`max` thinking by default** and full **1,048,576-token context + Pixtral 30L vision**.

Built on top of [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (pinned to `e51828e9` — Wave-1/Wave-2 GB10 Tensor Core DSA/GDP/indexer, `ldmatrix_x4`/small-M MXFP8, HFMA2 MoE decode, fused TP=2 MTP AllReduce, early RoCEv2 overlap, `malloc_trim`, and `tool_choice: "none"` fix), plus four surgical, cleanly tested patches (inspired in part by [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)'s selective 4-bit MSE-clipping study):

1. **`patches/0001-nvfp4-mse-clipped-mtp-and-selective-trunk.patch`**:
   - Bandwidth-saturated **MSE-optimal block-16 range-clipped NVFP4** (`E2M1` + block-16 `FP8 E4M3` scales + per-row `FP32` global scale, searching 7 shrink factors per block at load time — cutting quantization MSE by 18%, `rel_l2: 0.0970 → 0.0879`, `kernel_vs_deq = 6.7e-8`).
   - Applied to **MTP draft `lm_head`** (`1.819 ms → 0.972 ms` = `233.5 GB/s`, 96% of GB10 peak), **MTP draft layer dense projections**, **32 GDP projections**, and **28 MoE shared experts** for bandwidth-bound decode (`T <= 8`, automatic MXFP8 Tensor Core fallback for `T > 8` and prefill).
   - Keeps **all 8 SparseMQA attention layers**, **all 4 early Dense FFNs**, **all 28 MoE latent projections & routers (`down_proj`/`up_proj`/`gate`)**, and **target `lm_head`** in exact MXFP8 / BF16.
   - Pure **100% lossless trunk mode** is one env toggle away (`CHONKENGINE_NVFP4_GDP=0 CHONKENGINE_NVFP4_SHARED=0` → `99.3 tok/s` stoch / `113.6 tok/s` greedy / `541 tok/s` `B=32`, `6/6` byte-exact greedy parity).
2. **`patches/0002-concurrency-moe32-wideres32-dynamic-mtp.patch`**:
   - Eliminates the double `T > 8` concurrency cliff by raising `kMoeDecodeMaxTokens` from `8 → 32` (strided `moe_group_decode_kernel`, zero-padding exact-BF16 W4A16 grouped MoE decode up to `T = 32`) and `kWrLowLatencyMaxT` from `8 → 32` (`256 KiB` pipelined RDMA WideRes AllReduce).
   - Adds **per-request exact-MLE EMA dynamic MTP depth** (`k ∈ {1, 2, 3}` adapting smoothly per request between prose, code, and math) and **auto-nomtp at `B >= 4`** for zero-overhead batched decode under concurrency.
3. **`patches/0003-reasoning-effort-aliases-and-default-max.patch`**:
   - Maps OpenAI / Moss `reasoning_effort` values (`xhigh → max`, `medium → high`, `minimal/off/none → low`) and defaults omitted `reasoning_effort` to `CHONKENGINE_DEFAULT_REASONING_EFFORT` (`max`).
4. **`patches/0004-block-verification-dyn-greedy-and-prefill4k.patch`**:
   - Adds exact lossless **Block Verification** (`CHONKENGINE_BLOCK_VERIFY=1`), dynamic per-request MTP depth for greedy decode (`CHONKENGINE_DYN_GREEDY=1`), and `64 MiB` RDMA large slots (`kTrailerBytesBits=27`) enabling `4096`-token prefill chunks.

---

## Headline Results (Live HTTP Streaming, `reasoning_effort=max`)

Measured via [`ab_bench.py`](ab_bench.py) + concurrent `B=16`/`B=32` bursts on 2× NVIDIA DGX Spark (CUDA 13.0, dual-rail 200GbE RoCEv2 MTU 9000, Cortex-X925 big-core pinning `5-9,15-19`, full 1M context + Pixtral 30L vision):

| Stage / Configuration | B=1 Stoch `max` (`temp=1.0`) | B=1 Greedy `max` (`temp=0.0`) | `B=4` | `B=8` | `B=16` | `B=32` | Prefill (`3.9K` tok) | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Initial baseline (`0db391ee`, `drafts=3`) | `71.06 tok/s` | `85.23 tok/s` | `88.11` | — | — | — | `2,487` | 5/5 |
| Round 1 tuned (`0db391ee`, `drafts=1`, MTU 9000) | `82.55 tok/s` | `92.89 tok/s` | `178.47` | — | — | — | `2,598` | 5/5 |
| Stock upstream `55b0a630` (`--spec auto`) | `86.03 tok/s` | `99.56 tok/s` | `184.41` | `194.2` | — | — | `2,749` | 5/5 |
| **Lossless Trunk Mode** (`GDP=0, SH=0` + NVFP4 MTP + `T<=32` conc + dyn MTP) | **`99.33 tok/s`** | **`113.57 tok/s`** | **`207.5`** | **`278.2`** | **`362.5`** | **`541.3`** | **`2,832`** | **49/50 GSM8K · 156/174 · 6/6 byte-exact** |
| **v2 Winner (`55b0a630` + patches 1–4)** | `114.1 tok/s` | `125.7 tok/s` | `219.9` | `282.4` | `361.2` | `541.3` | `2,994` | 49/50 GSM8K · 157/174 (90.2%) · 8/8 E2E |
| **Current Default (`e51828e9` Wave-2 + patches 1–4)** | **`116.5 tok/s`** | **`130.4 tok/s`** | **`222.9`** | **`281.6`** | **`412.7`** | **`605.3`** | **`5,163`** *(up to **`6,148`** @ 32K)* | **5/5 A/B · 5/5 needles (4K–64K) · All GPU tests** |
| **Total Gain vs Initial / Stock `55b0a630`** | **`+64.0%` / `+35.4%`** | **`+53.0%` / `+31.0%`** | **`+153.0%` / `+20.9%`** | **`+45.0%`** | — | — | **`+107.6%` / `+87.8%`** | **Zero degradation** |

### Workload Breakdown (`e51828e9` + patches 1–4, `reasoning_effort=max`)
- **Math (`max`):** **`145.3 tok/s`** stoch (greedy: **`146.5 tok/s`**)
- **Code (`max`):** **`105.8 tok/s`** stoch (greedy: **`114.3 tok/s`**)
- **Prose (`max`):** **`98.5 tok/s`** stoch
- **Per-user under concurrency:** `55.7 tok/s/user` @ `B=4` · `35.2 tok/s/user` @ `B=8` · `25.8 tok/s/user` @ `B=16` · `18.9 tok/s/user` @ `B=32`
- **Cold prefill sweep (`needle=True` on all):** `4.4K`: **`5,076 tok/s`** (`0.86 s`) · `17.4K`: **`6,069 tok/s`** (`2.86 s`) · `34.7K`: **`6,148 tok/s`** (`5.64 s`) · `69.2K`: **`5,768 tok/s`** (`12.00 s`)

---

## Quality & Verification Gates

Every promoted optimization passed strict multi-benchmark quality gates with **zero regression**:

| Evaluation Gate | Exact MXFP8 Trunk (`Lossless Mode`) | **Default Winner (`MSE-NVFP4 GDP+Shared`)** |
|---|---:|---:|
| **GPU Superkernel Unit Suite** (`./build/tests/test_superkernels`) | `24/24 PASS` | **`24/24 PASS`** (`kernel_vs_deq = 6.7e-8`, `M=16,24,32` MoE parity) |
| **End-to-End API Suite** (`scripts/e2e_verify.py`) | `8/8 PASS` | **`8/8 PASS`** (streaming, reasoning, tools, JSON schema, Pixtral vision, sparse DSA needle, radix prefix cache, `B=4`) |
| **GSM8K-50** (`temp=0, effort=low`) | `49/50 (98.0%)` | **`49/50 (98.0%)`** *(identical score & identical single miss `#12`)* |
| **174-Task 7-Domain Eval** (`quality_eval.py --effort max`) | `156/174 (89.66%)` | **`157/174 (90.23%)`** *(ahead of MXFP8 baseline!)* |
| ↳ Math CoT (50) | `46/50 (92.0%)` | **`47/50 (94.0%)`** |
| ↳ Python Code (30) | `16/30 (53.3%)` | **`17/30 (56.7%)`** |
| ↳ STEM & Logic (30) | `30/30 (100.0%)` | `29/30 (96.7%)` |
| ↳ Tool Calling (20) | `20/20 (100.0%)` | **`20/20 (100.0%)`** |
| ↳ JSON Schema (20) | `20/20 (100.0%)` | **`20/20 (100.0%)`** |
| ↳ Long Context up to 65K (12) | `12/12 (100.0%)` | **`12/12 (100.0%)`** |
| ↳ Pixtral 30L Vision (12) | `12/12 (100.0%)` | **`12/12 (100.0%)`** |
| **Byte-Exact Greedy Parity** (`NVFP4 draft=1` vs `0`) | `6/6` (100% byte-identical) | — |

Raw JSON logs are included in [`benchmarks/`](benchmarks/).

---

## Experiments Tested & Rejected (Do Not Repeat)

| Experiment | Measured Result | Decision |
|---|---|---|
| Global `--use_fast_math` on CUDA | Dropped `B=1` MTP acceptance `88.5% → 33.3%` due to draft/verify drift | **Rejected** (keep exact IEEE FP32 CUDA flags) |
| NVFP4 on 4 early Dense FFN layers (`DENSE_FFN=1`) | Lowered greedy code speed `113.5 → 102.2 tok/s` from acceptance dip | **Rejected** (keep Dense FFNs in exact MXFP8) |
| OCP MXFP8 on `routed_expert_up_proj` (`FP8_UP_PROJ=1`) | Crashed `B=8` MTP acceptance `81.3% → 50.0%` (abliterated checkpoint edited `up_proj`) | **Rejected** (keep exact BF16) |
| OCP MXFP8 on `routed_expert_down_proj` (`FP8_DOWN_PROJ=1`) | Slower on stochastic `max` (`92.3` vs `97.7`) and `B=8`, plus lossy | **Rejected** (keep exact BF16) |
| `mxfp8_gemv_kernel` `RowsPerWarp=4` (`GEMV_R4=1`) | `+0.16 ms` slower on `T=4` verify | **Rejected** |
| Lowering A8 GEMM crossover (`GEMM_MIN_T=5`) or raising (`17`) | `+2.93 ms` slower at `T=8` (`min=5`), `-5.5 tok/s` at `B=16` (`min=17`) | **Rejected** (keep `tokens > 8`) |
| Fused 1-CTA `moe_route_and_group_decode` | `+0.16 ms` slower on `T=4` verify vs PDL-overlapped separate kernels | **Rejected** |
| NVFP4 draft `lm_head` at `rows > 4` (`B=8, 16`) | `-6.8 tok/s` at `B=8` and `-12.4 tok/s` at `B=16` vs MXFP8 Tensor Cores | **Rejected** (guard NVFP4 draft head to `rows <= 4`) |
| MSE-clipped NVFP4 on **target** `lm_head` (`CHONKENGINE_NVFP4_LM_HEAD=1`) | Verify dropped `-0.83 ms`, but MTP acceptance crashed `89.6% → 64.6%` (`204.1 → 161.3 tok/s`, `-21%`) from logit drift across 248K vocab | **Rejected** (keep target `lm_head` exact MXFP8) |
| PDL first-chunk weight preload (`pre_w`) in `mxfp8_gemv` / `nvfp4_gemv` | Extra live registers crossed GB10's 64-reg SM occupancy cliff (`B=8` dropped `282.8 → 266.8 tok/s`, `B=4` `219.9 → 209.6`) | **Rejected** |
| Fused `moe.gate + moe.down_proj` BF16 GEMV (`T=2..4`, bit-exact) | Dead-even on live HTTP (`111.79` vs `111.76`, `219.18` vs `219.68`, `281.71` vs `281.79`) — confirms DRAM-bandwidth wall | **Rejected** (not worth extra code complexity) |
| `nvfp4_gemv` `RowsPerWarp=2` at `T=3,4` | `+0.23 ms` slower on `T=4` verify | **Rejected** (keep `RowsPerWarp=1`) |
| `CHONKENGINE_L2_HINTS=1` (CUDA 13.0) | Flat (`15.27` vs `15.32 ms`), known ptxas bugs before CUDA 13.4 | **Rejected** |

---

## Quick Start

### 1. Tune both Sparks (MTU 9000 + `performance` governor)
```bash
./tune-host.sh
```

### 2. Download weights (63.3 GB) & sync to worker Spark over 200GbE
```bash
# Default: abliterated OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
./download.sh

# Or official Mistral checkpoint:
# REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview HF_TOKEN=hf_... ./download.sh
```

### 3. Build patched `chonkengine-dual-sparks`, run 24 GPU tests, and sync binaries
```bash
./build.sh
```

### 4. Start the OpenAI-compatible server (`mistral-5-nano`, default `max` thinking)
```bash
# Default high-speed mode (116.5 tok/s stoch, 130.4 tok/s greedy, 223/282/413/605 tok/s B=4..32, 5.1–6.1K prefill):
./start.sh

# Or 100% lossless trunk mode (99.3 tok/s stoch, 113.6 tok/s greedy, 541 tok/s B=32):
# CHONKENGINE_NVFP4_GDP=0 CHONKENGINE_NVFP4_SHARED=0 ./start.sh

./status.sh
```

### 5. Run the reproducible A/B benchmark
```bash
python3 ./ab_bench.py http://127.0.0.1:8000 my_run mistral-5-nano
```

---

## Example API Request

`reasoning_effort` defaults to **`max`** when omitted, and accepts `low`, `high`, `max`, plus aliases `xhigh` (`→ max`), `medium` (`→ high`), and `none`/`off`/`minimal` (`→ low`):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Prove there are infinitely many primes congruent to 3 mod 4."}]
  }'
```

---

## License & Credits

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)). Credit to [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) for the native Blackwell `sm_121a` TP=2 RoCEv2 engine, [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) for the selective 4-bit MSE-clipping & GSM8K-50 evaluation insights, Mistral AI for Mistral 5 Nano, and OpenUncensored for the abliterated checkpoint.
