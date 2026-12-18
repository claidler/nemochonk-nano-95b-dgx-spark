# NemoChonk-Nano-95B-A7B on 2× NVIDIA DGX Spark (TP=2 RoCEv2 + Lossless NVFP4 MTP Draft Head)

High-throughput, **100% lossless** serving recipe for [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (or official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) on **2× NVIDIA DGX Spark** (GB10 `sm_121a`, 121 GiB UMA each, dual-rail 200GbE ConnectX-7 RoCEv2).

Built on top of [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (pinned to `55b0a630`), plus two surgical, verified patches:
1. **`patches/0001-nvfp4-lossless-mtp-draft-lm-head.patch`**: Bandwidth-saturated **NVFP4 (`E2M1` + block-16 `FP8 E4M3` scales + per-row `FP32` global scale) draft-only `lm_head`** for Multi-Token Prediction (MTP). Cuts draft `lm_head` bandwidth by **45.3%** (`415 MB → 227 MB`, `1.819 ms → 0.972 ms` = `233.5 GB/s`, 96% of GB10 peak) while keeping the target trunk verification in exact OCP MXFP8 — delivering **100% byte-identical greedy output** (`6/6` exact parity) and **+13–14% faster live decode** over stock `chonkengine-dual-sparks`.
2. **`patches/0002-reasoning-effort-aliases.patch`**: Maps OpenAI / Moss `reasoning_effort` values (`xhigh → max`, `medium → high`, `minimal/off/none → low`) alongside native Mistral levels (`low`, `high`, `max`).

---

## Headline Results (Live HTTP Streaming, `reasoning_effort=max`)

Measured via [`ab_bench.py`](ab_bench.py) on 2× NVIDIA DGX Spark (CUDA 13.0, dual-rail 200GbE RoCEv2 MTU 9000, Cortex-X925 big-core pinning `5-9,15-19`, full 1,048,576 context window + Pixtral 30L vision enabled):

| Stage / Configuration | B=1 Stoch `max` (`temp=1.0`) | B=1 Greedy `max` (`temp=0.0`) | Concurrent `B=4` | Concurrent `B=8` | Prefill (`3.9K` tok) | Quality |
|---|---:|---:|---:|---:|---:|---|
| Initial baseline (`0db391ee`, `--spec mtp`, `drafts=3`) | `71.06 tok/s` | `85.23 tok/s` | `88.11 tok/s` | — | `2,487 tok/s` | 5/5 |
| Round 1 tuned (`0db391ee`, `drafts=1`, `maxB=1`, MTU 9000, big cores) | `82.55 tok/s` | `92.89 tok/s` | `178.47 tok/s` | — | `2,598 tok/s` | 5/5 |
| Upstream `55b0a630` (`--spec auto`, MXFP8 draft head) | `86.03 tok/s` | `99.56 tok/s` | `184.41 tok/s` | `194.2 tok/s` | `2,749 tok/s` | 5/5 |
| **Final Winner (`55b0a630` + NVFP4 draft `lm_head`, 100% lossless)** | **`97.18–97.65 tok/s`** | **`113.43–113.50 tok/s`** | **`203.94 tok/s`** | **`198.97 tok/s`** | **`2,832.5 tok/s`** | **5/5 + 100% parity** |
| **Total Gain vs Initial Baseline** | **`+36.8%`** | **`+33.1%`** | **`+131.5%`** | — | **`+13.9%`** | **Zero loss** |
| **Gain vs Stock `55b0a630`** | **`+13.0%`** | **`+13.9%`** | **`+10.6%`** | **`+2.5%`** | **`+3.0%`** | **Zero loss** |

### Breakdown by Workload (`ab_final_winner.json` / `ab_r2c_nvfp4_auto21_recheck.json`, `reasoning_effort=max`)
- **Code (`temp=1.0, max`):** `90.25 tok/s` | **Greedy:** `103.46 tok/s`
- **Math (`temp=1.0, max`):** `121.64 tok/s` | **Greedy:** `123.54 tok/s`
- **Prose (`temp=1.0, max`):** `81.07 tok/s`
- **Long-context needle (65,742 tok prompt):** `111.5 tok/s` decode, 100% recall

---

## Microbenchmark & Kernel Analysis (`chonkengine-profile`, TP=2)

`nsys` profiling on stock `55b0a630` revealed that **`lm_head` accounted for 86% of 3-token MTP draft time** (`1.819 ms × 3 = 5.46 ms` out of `6.30–7.74 ms`). Upstream previously tested block-32 `UE8M0` MXFP4 for the draft head and reverted it because coarse power-of-two scales degraded MTP acceptance. Switching to **NVFP4** (block-16 `FP8 E4M3` scales + per-row `FP32` global scale = ~8× finer scale precision) eliminated acceptance loss completely while saturating GB10 DRAM bandwidth:

| Microbenchmark (`chonkengine-profile`, `B=1`/`B=4`/`B=8`) | Stock `55b0a630` | **+ NVFP4 Draft Head (`rows <= 4`)** | Delta |
|---|---:|---:|---:|
| `lm_head` T=1 kernel (`nsys` median) | `1.819 ms` | **`0.972 ms`** (`233.5 GB/s`) | **`-46.6%`** |
| 3-token MTP draft latency (`B=1`) | `7.74 ms` | **`4.78 ms`** | **`-38.2%`** |
| `B=1` MTP-3 step latency / throughput | `24.77 ms` (`138.80 tok/s`) | **`21.78 ms` (`157.86 tok/s`)** | **`+13.7%`** |
| `B=1` MTP acceptance rate (32 steps) | `81.25%` (`3.44 tok/step`) | **`81.25%` (`3.44 tok/step`)** | **`0.00%` (identical)** |
| `B=4` MTP-3 throughput | `378.45 tok/s` | **`395.70 tok/s`** | **`+4.6%`** |
| `B=8` MTP-3 throughput (auto MXFP8 fallback at `rows > 4`) | `632.60 tok/s` | **`632.60 tok/s`** | **`0.0%` (no regression)** |

---

## Verification & Quality Assurance

Every promoted change passed four independent verification gates:

1. **GPU Superkernel Unit Tests (`./build/tests/test_superkernels`) — 23/23 PASS:**
   - Includes `test_nvfp4_linear` verifying exact parity between `nvfp4_gemv_kernel` and host FP32 dequantization across `T = 1, 2, 4, 8` (`kernel_vs_deq = 6.8e-8`).
2. **Byte-Exact Greedy Parity (`CHONKENGINE_NVFP4_DRAFT_HEAD=1` vs `0`) — 6/6 IDENTICAL:**
   - Math, Python code, logic, Moss `reasoning_effort="xhigh"`, Moss `reasoning_effort="none"`, and abliteration prompt produced **100% byte-identical** reasoning and content outputs.
3. **End-to-End API Verification (`scripts/e2e_verify.py`) — 8/8 PASS:**
   - `/v1/models` (`ctx=1048576`), streaming + reasoning tokens, tool calling, structured JSON schema, Pixtral 30L vision, 3,944-tok sparse DSA needle, radix prefix cache (`3,904` cached tokens), and concurrent `B=4`.
4. **7-Domain Multi-Task Evaluation (`scripts/quality_eval.py --effort max`, 174 tasks):**
   - **STEM & Logic:** `30/30` (**100.0%**)
   - **Tool Calling:** `20/20` (**100.0%**)
   - **JSON Schema:** `20/20` (**100.0%**)
   - **Long Context (up to 65K tokens):** `12/12` (**100.0%**)
   - **Pixtral 30L Vision:** `12/12` (**100.0%**)
   - **Math CoT (`effort=max`):** `46/50` (**92.0%**)
   - Full raw results saved in [`benchmarks/quality_final_nvfp4.json`](benchmarks/quality_final_nvfp4.json).

---

## Experiments Tested & Rejected (Do Not Repeat)

| Experiment | Measured Result | Decision |
|---|---|---|
| Global `--use_fast_math` on CUDA | Dropped `B=1` MTP acceptance from `88.54% → 33.33%` and slowed draft from `6.30 → 7.51 ms` due to draft/verify numerical drift | **Rejected** (keep exact IEEE FP32 CUDA flags) |
| OCP MXFP8 on `routed_expert_up_proj` (`CHONKENGINE_FP8_UP_PROJ=1`) | Crashed `B=8` MTP acceptance `81.25% → 50.00%` (abliterated checkpoint modified `up_proj`) | **Rejected** (keep exact BF16) |
| OCP MXFP8 on `routed_expert_down_proj` (`CHONKENGINE_FP8_DOWN_PROJ=1`) | Slower on live stochastic `max` (`92.30` vs `97.65 tok/s`) and `B=8` (`191.48` vs `198.97 tok/s`), plus lossy | **Rejected** (keep exact BF16) |
| Fused 1-CTA `moe_route_and_group_decode` | Added `+0.16 ms` to `T=4` verify (`17.00 → 17.16 ms`) due to higher SMEM/barrier occupancy cost vs PDL-overlapped separate kernels | **Rejected** |
| `--spec auto` overrides (`stoch_cap=1`, `stoch_cap=3`, `batch_cap=2/3`) | `stoch_cap=1` (`91.39`) and `stoch_cap=3` (`94.38`) both trailed default `stoch_cap=2` (`97.65 tok/s`); `batch_cap>=2` exceeded `kMoeDecodeMaxTokens=8` and dropped `B=4` from `203.9 → 137.0 tok/s` | **Rejected** (upstream `--spec auto` defaults `2/1` are Pareto-optimal) |
| `CHONKENGINE_L2_HINTS=1` (CUDA 13.0) | Flat (`15.27` vs `15.32 ms`), known ptxas issues before CUDA 13.4 | **Rejected** |
| `--prefill-chunk 4096` | Slightly slower than `2048` | **Rejected** |

---

## Hardware Topology Assumed

- **Head Spark (`rank 0`):** `192.168.100.1` (rail A: `enp1s0f0np0` / `rocep1s0f0`), `192.168.100.2` (rail B: `enP2p1s0f0np0` / `roceP2p1s0f0`), GID `3`
- **Worker Spark (`rank 1`):** `192.168.100.3` (rail A), `192.168.100.4` (rail B), GID `3`
- Passwordless SSH from head Spark to `WORKER_HOST` (`192.168.100.3`) and passwordless `sudo` for MTU/governor tuning (optional — all env vars can be overridden).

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

### 3. Build patched `chonkengine-dual-sparks`, verify GPU kernels, and sync binaries
```bash
./build.sh
```

### 4. Start the OpenAI-compatible server on port `8000`
```bash
./start.sh
./status.sh
```

Key environment overrides for `./start.sh`:
- `CHONKENGINE_NVFP4_DRAFT_HEAD=1` (default `1` — set `0` to disable NVFP4 draft head and use stock MXFP8 draft head)
- `MODEL_DIR`, `MODEL_ID`, `PORT`, `CTX` (default `1048576`), `SPEC` (default `auto`), `MTP_DRAFTS` (default `3`), `NO_VISION` (default `0`), `API_KEY` (optional)

### 5. Run the reproducible A/B speed & quality benchmark
```bash
python3 ./ab_bench.py http://127.0.0.1:8000 my_run
```

---

## Example API Request (`reasoning_effort: "max"` or `"xhigh"`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano-95b-a7b-uncensored",
    "reasoning_effort": "max",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Prove there are infinitely many primes congruent to 3 mod 4."}]
  }'
```

---

## License & Credits

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)). Huge credit to [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) for the native Blackwell `sm_121a` TP=2 RoCEv2 engine, Mistral AI for NemoChonk-Nano-95B-A7B, and OpenUncensored for the abliterated checkpoint.
