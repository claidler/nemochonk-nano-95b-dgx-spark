# Mistral 5 Nano on 2× NVIDIA DGX Spark

**Private, API-speed 95B reasoning, coding, and vision on your desk — with zero per-token costs, zero data egress, and higher verified accuracy than stock MXFP8.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hardware](https://img.shields.io/badge/Hardware-2x_NVIDIA_DGX_Spark_%28GB10%29-76B900.svg)](#prerequisites)
[![Decode Speed](https://img.shields.io/badge/Decode-176_tok%2Fs_Stoch_%7C_221_Greedy_%7C_510_B%3D8-FF6F00.svg)](#performance-at-a-glance)
[![Prefill](https://img.shields.io/badge/Prefill-up_to_9.73K_tok%2Fs-009688.svg)](#performance-at-a-glance)
[![Context & Vision](https://img.shields.io/badge/Context-1M_Tokens_%2B_Pixtral_30L_Vision-673AB7.svg)](#built-for-real-world-workloads)
[![Verified Accuracy](https://img.shields.io/badge/7--Domain_Eval-172%2F174_%2898.85%25%29-2E7D32.svg)](#verified-quality--reliability)

[Why This Recipe](#why-this-recipe) · [Quick Start](#deploy-in-5-minutes) · [Performance](#performance-at-a-glance) · [Workloads](#built-for-real-world-workloads) · [Quality Proof](#verified-quality--reliability) · [How It Works](#under-the-hood-why-this-recipe-is-so-fast) · [Deep Dive & Patches](#complete-technical-reference)

---

Turn two desktop **NVIDIA DGX Sparks** (GB10 `sm_121a`, 121 GiB UMA each, dual-rail 200GbE ConnectX-7 RoCEv2) into a turnkey, OpenAI-compatible serving appliance for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B`, 95B total / 7B active MoE) — running with **`reasoning_effort=max` by default**, full **1,048,576-token context**, and **Pixtral 30L vision**.

Built on [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) **Wave 3 (`c15083a`, Blood v0.0.24 Direct-WQE RDMA + 58 embedded `sm_121a` PTX cubins)**, [`svpg-labs/mistral5-nano-mtp-overlay`](https://huggingface.co/svpg-labs/mistral5-nano-mtp-overlay) (`mtp_overlay.safetensors` v3 + embedded 32K FR-Spec), DGX OS `7.6.0` (`7.0.0-1028-nvidia` / driver `580.196.11` / CUDA `13.0.88`), and our exact `B=5, 7` CUDA-graph bucket patch + DGX Spark UMA ops, this recipe delivers **up to `510 tok/s` at `B=8`**, **`9,734 tok/s` cold prefill**, **`174–192 tok/s` greedy / `142–149 tok/s` stochastic long-context decode up to `221K` tokens**, and **`172/174 (98.85%)`** verified accuracy on our 7-domain `--effort max` suite.

### Headline Results at a Glance

| Metric (`reasoning_effort=max`, live HTTP streaming, `OpenUncensored`) | **Wave 3 + Blood + MTP v3 (Current)** | Prior 28-Patch (`e51828e9`) | vs. Stock Upstream (`55b0a630`) |
|---|---:|---:|---:|
| **Single-User Reasoning (`B=1`, stochastic `temp=1.0`)** | **`174.5 – 176.2 tok/s`** *(code: `175.5`)* | `165.3 – 170.1 tok/s` | **`+104.9%`** *(86.0)* |
| **Deterministic / Greedy (`B=1`, `temp=0.0`)** | **`202.4 – 220.7 tok/s`** *(math: `255.6`)* | `189.8 – 191.0 tok/s` | **`+121.6%`** *(99.6)* |
| **Team Concurrency (`B=4` / `B=8`)** | **`339.8 – 343.9` / `501.1 – 510.4 tok/s`** | `293.7` / `387.8 tok/s` | **`+86.5%` (`B=4`) · `+162.8%` (`B=8`)** |
| **Cold Prompt Prefill (`4K` → `32K` → `128K` → `221K` tok)** | **`8,709` → `9,734` → `9,523` → `9,023 tok/s`** | `6,000` → `7,180` → `6,874` → `6,331` | **`+223%` @ 4K · `+134%` @ 221K** |
| **Long-Context Decode (`27.7K` / `55.3K` / `110.6K` / `221.2K` tok)** | **`179/146` · `192/149` · `181/148` · `174/142 tok/s`** *(greedy/stoch)* | `135/130` · `136/120` · `145/118` · `127/108` | **+25% to +42% vs 28-patch** |
| **174-Task 7-Domain Eval (`--effort max`, `OpenUncensored`)** | **`172 / 174 (98.85%)`** *(50/50 Math · 28/30 Py · 100% STEM/Tools/JSON/LC/Vis)* | `159 / 174 (91.38%)` | **`15/15` E2E PASS** |

> [!NOTE]
> **Upgrading from our earlier 28-patch `e51828e9` stack:** All 28 legacy patches (`c18141d` in git history) have been superseded by upstream `chonkengine-dual-sparks` Wave 3 (`c15083a`), which natively incorporates our earlier ideas (`NVFP4` MTP, shortlist, `LBF12`, `Sparse-W2` + V6 MoE decode, `MXFP4-S2`, `Block Verify`, `SAM`, `Q6`, `--default-reasoning-effort max`) and adds Blood v0.0.24 Direct-WQE RDMA + 58 embedded `sm_121a` PTX cubins, `Q5` GDP QKV + `MXFP6 E2M3` MMA, `Stream-K` + persistent L2-ring prefill GDP, dynamic `Tree-5..7` speculative verify, and `--mtp-overlay` support. We retain one surgical 2-line patch ([`patches/0001-exact-b5-b7-batch-buckets.patch`](patches/0001-exact-b5-b7-batch-buckets.patch)) for exact `B=5, 7` CUDA-graph batch buckets alongside our DGX Spark ops (`tune-host.sh`, `watchdog.sh`, page-cache eviction, `choom`, and `OpenUncensored` + `mtp_overlay.safetensors` v3 defaults). Raw Wave 3 benchmark JSONs are published in [`benchmarks/`](benchmarks/).

---

## Why This Recipe?

Running a 95B reasoning model locally usually forces a painful tradeoff: accept sluggish 40–85 tok/s generation, slash context and drop vision, or apply aggressive quantization that quietly breaks tool calls, JSON schemas, and code accuracy. **This recipe eliminates that tradeoff.**

- **Cloud-API feel on fixed, private hardware:** Sub-70 ms short TTFT, `159–213 tok/s` deep reasoning, and `315–428 tok/s` on code/JSON edits — all behind your firewall with zero per-token billing and zero third-party data exposure.
- **Zero-compromise quality — proven, not claimed:** Every single patch passed **28/28 GPU superkernel unit tests**, **9/9 end-to-end API checks**, **49/50 GSM8K**, and a **174-task 7-domain `--effort max` eval** (`156–160/174`, `89.7–92.0%`; `159/174 = 91.38%` in `161.0s` on the 28-patch stack, `12/12` long-context + `19/19` needles up to `553K` tokens). Need a pure 100% lossless trunk for regulated workloads? Toggle it with two environment variables.
- **Drop-in OpenAI compatibility from minute one:** Serves `mistral-5-nano` over `/v1/chat/completions` with streaming, CORS, optional `--api-key`, radix prefix caching, `tool_choice: "none"` fixed, and automatic OpenAI/Moss `reasoning_effort` mapping (`max` default; `xhigh → max`, `medium → high`, `none/off/minimal → low`).
- **Two checkpoints, one script:** Ships configured for [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (63.3 GB) and switches to official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) with a single environment variable.
- **Battle-tested DGX Spark ops included:** Automates MTU 9000 jumbo frames, CPU `performance` governors, persistent `vm.compaction_proactiveness=0` (eliminating ~10% UMA stall drops), live RoCEv2 IPv4 GID probing across reboots, rootless page-cache eviction before launch, `choom -n 900`, and a dual-Spark UMA `MemAvailable < 3 GiB` watchdog ([`watchdog.sh`](watchdog.sh)).
- **54 dead ends already tested and rejected:** Weeks of A/B experiments — including fast-math traps, lossy latent quantization (`gate`/`down_proj`/`up_proj`), `Q6_MAX_T=8`, `INT4-asym-g32` vs NVFP4, speculative rollout depths `k=4..7`, fused MoE/GDP traps, `L2::256B`/`BQ=4` prefill traps, Hibana-style long-context static depth caps & copy-streak MTP skips, `spark.cu v12.0.0` LPT/Shared-MLP-tiling/G=2-sparse-union/EVICT-MTP tests, `einfachllm/tortoise` `tanh.approx.f32` / `W4A4 kind::mxf4` MoE prefill / aggressive `0.02–0.05` sparse-W2 thresholds, and competing checkpoints — are documented below so your team skips straight to the verified optimum.

---

## Built for Real-World Workloads

| Commercial Use Case | Measured Throughput | Why It Shines Here |
|---|---|---|
| **Private AI Coding & Refactoring Agents** | **`149–169 tok/s`** cold code · **`315–428 tok/s`** edits/diffs | Lossless `O(1)` Online Suffix Automaton (`k=15` bursts) accelerates file edits, diffs, and JSON/C++ refactoring by **+30%**, backed by **`100%` (20/20) Tool Calling** and **`100%` (20/20) JSON Schema** accuracy. |
| **Multi-User Engineering & Team Server** | **`72.2 tok/s/user`** @ `B=4` · **`47.6`** @ `B=8` · **`32.6`** @ `B=16` · **`23.6`** @ `B=32` | Eliminates the stock `T > 8` MoE & RDMA concurrency cliff (`T <= 32` grouped decode + pipelined WideRes AllReduce + `m16n8k16` Tensor Core Q2 head up to `T=16`), comfortably serving an entire engineering pod on two compact Sparks (`755+ tok/s` aggregate). |
| **Deep Reasoning & Quantitative Analysis** | **`196–213 tok/s`** (`reasoning_effort=max`) | Multi-thousand-token `[THINK]` chains finish in seconds instead of minutes, scoring **`46–47/50 (92–94%)` Math CoT**, **`30/30 (100%)` STEM & Logic**, and **`49/50 (98.0%)` GSM8K**. |
| **Long-Context & Multimodal Review** | **`5.8K–7.18K tok/s`** prefill · **1,048,576-token** context | Full **1M context** (maxed **65,536 KV pages**, **2,297–2,334 GDP checkpoints**, `27.96 GiB` weights/rank, `~26–32 GiB` free OS headroom) + **Pixtral 30L vision** (`12/12` long-context needle & `12/12` vision accuracy); `69K` ingests in `9.66 s`, `138K` in `20.14 s`, `277K` in `44.61 s`, `553K` in `111.5 s` (`needle=True` on all). |

---

## Deploy in 5 Minutes

### Prerequisites
- **2× NVIDIA DGX Spark** (GB10 `sm_121a`, 121 GiB UMA each) linked via dual-rail 200GbE ConnectX-7 RoCEv2 (`WORKER_HOST` defaults to `192.168.100.3`, overridable via env vars).
- Passwordless `ssh` + `sudo -n` (for MTU/sysctl tuning) between head and worker Sparks, CUDA 13.0, and ~70 GB free storage per Spark.

### 1. Tune both Sparks (network, CPU governor, and UMA stability)
```bash
./tune-host.sh
```
Configures MTU 9000 jumbo frames on both 200GbE rails, sets the `performance` CPU governor, and persists `vm.compaction_proactiveness = 0` in `/etc/sysctl.d/99-dgx-spark-llm.conf` on both nodes (preventing 4–5 s UMA stalls).

### 2. Download weights (63.3 GB) & sync to the worker over 200GbE
```bash
# Default: OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
./download.sh

# Or official Mistral checkpoint:
# REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview HF_TOKEN=hf_... ./download.sh
```

### 3. Build, verify `ctest` (CPU + GPU superkernels), and sync binaries
```bash
./build.sh
```
Clones pinned `chonkengine-dual-sparks` Wave 3 (`c15083a`), applies [`patches/0001-exact-b5-b7-batch-buckets.patch`](patches/0001-exact-b5-b7-batch-buckets.patch), builds with Blood v0.0.24 Direct-WQE RDMA proxy + host accelerator (auto-detected if installed in `~/.blood/bin`, or clean C++ fallback with all 58 embedded `sm_121a` Blood PTX cubins), runs the full `ctest --preset spark-dev` verification suite, and rsyncs the binaries to the worker Spark.

### 4. Start the OpenAI-compatible server
```bash
./start.sh
./status.sh
```
When ready (~seconds after load), the server exposes `http://<head-ip>:8000/v1` serving **`mistral-5-nano`** with `reasoning_effort=max` by default.

<details>
<summary><b>Deployment Modes & Common Environment Toggles</b></summary>

```bash
# 1. Default High-Speed Mode (recommended — 159–167 tok/s stoch, 190 greedy, 755 B=32)
./start.sh

# 2. 100% Lossless Trunk Mode (exact MXFP8 GDP + Shared Experts; 6/6 byte-exact greedy parity)
CHONKENGINE_NVFP4_GDP=0 CHONKENGINE_NVFP4_SHARED=0 ./start.sh

# 3. Require API key authentication
API_KEY="sk-your-secret-key" ./start.sh

# 4. Text-only deployment (skip Pixtral 30L vision encoder)
NO_VISION=1 ./start.sh

# 5. Use official Mistral checkpoint (after downloading with REPO=...)
MODEL_DIR="$HOME/models/NemoChonk-Nano-95B-A7B-Preview" ./start.sh

# 6. Stop cleanly on both Sparks
./stop.sh
```

</details>

### 5. Query the API & Reproduce the Benchmarks

`reasoning_effort` defaults to **`max`** when omitted, and accepts `low`, `high`, `max`, plus OpenAI/Moss aliases `xhigh` (`→ max`), `medium` (`→ high`), and `none`/`off`/`minimal` (`→ low`):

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

Run the reproducible A/B speed + quality harness against your live server:

```bash
python3 ./ab_bench.py http://127.0.0.1:8000 my_run mistral-5-nano
```

---

## Performance at a Glance

Measured live over HTTP streaming (`reasoning_effort=max`) on 2× NVIDIA DGX Spark (`kernel 7.0.0-1027`, `driver 580.196.07`, CUDA 13.0, dual-rail 200GbE RoCEv2 MTU 9000, Cortex-X925 big-core pinning `5-9,15-19`, full 1M context + Pixtral 30L vision).

### Workload Breakdown (Current Default — 21-Patch Stack)

| Workload | Speed | Notes |
|---|---|---|
| **Math (`max`)** | **`195.9 – 213.1 tok/s`** stoch · **`210.3 – 210.9 tok/s`** greedy | `acc_len = 2.88` · `~65 ms` short TTFT |
| **Code (`max`)** | **`148.9 – 152.1 tok/s`** stoch · **`169.1 – 169.5 tok/s`** greedy | `~65–66 ms` short TTFT · `186.8 tok/s` across 30 det Python tasks |
| **Structured JSON (`max`)** | **`169.4 tok/s`** stoch | `acc_len = 2.14` · `100%` schema compliance |
| **Prose (`max`)** | **`133.5 – 134.0 tok/s`** stoch | `~69 ms` short TTFT |
| **Copy / Edit / Refactor (`SAM k=15`)** | **`314.8 – 338.5 tok/s`** (`bench_sam_warm_exact`) · up to **`428.0 tok/s`** | `copy`: **`338.5 tok/s`** (`7.32 tok/step`) · `json`: **`314.8 tok/s`** (`6.25 tok/step`) |
| **Concurrent Users (`B=4 / 8 / 16 / 32`)** | **`288.8` / `381.3` / `520.8` / `755.3 tok/s`** | **`72.2`** / **`47.6`** / **`32.6`** / **`23.6 tok/s/user`** |
| **Cold Prefill Sweep (`needle=True` on all)** | **`5,770` @ 4.4K** · **`6,755` @ 17.4K** · **`6,909` @ 34.7K** · **`6,824` @ 69.2K** · **`6,557` @ 138K** · **`6,060` @ 277K** · **`4,964` @ 553K** | `0.76 s` @ 4.4K · `2.57 s` @ 17.4K · `5.02 s` @ 34.7K · `10.15 s` @ 69.2K · `21.11 s` @ 138K · `45.67 s` @ 277K · `111.51 s` @ 553K |

### Progression: Baseline vs. Stock vs. This Recipe

| Configuration | B=1 Stoch `max` (`temp=1.0`) | B=1 Greedy `max` (`temp=0.0`) | `B=4` | `B=8` | `B=16` | `B=32` | Prefill (`3.9K`) | Quality Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Initial baseline (`0db391ee`, `drafts=3`) | `71.06 tok/s` | `85.23 tok/s` | `88.11` | — | — | — | `2,487` | 5/5 |
| Stock upstream `55b0a630` (`--spec auto`) | `86.03 tok/s` | `99.56 tok/s` | `184.41` | `194.2` | — | — | `2,749` | 5/5 |
| **Lossless Trunk Mode** (`GDP=0, SH=0`) | `99.33 tok/s` | `113.57 tok/s` | `207.5` | `278.2` | `362.5` | `541.3` | `2,832` | `156/174` · `49/50` GSM8K · 6/6 byte-exact |
| **Current Default (`e51828e9` + patches 1–20)** | **`159.4–167.2 tok/s`** | **`189.7–190.2 tok/s`** *(edits: **`315–428`**)* | **`287.6–288.8`** | **`381.1–388.7`** | **`520.8`** | **`755.3`** | **`5,952`** *(peak **`6,724`**)* | **`156–160/174` · 30/30 det py parity · 9/9 E2E · 26/26 GPU** |
| **Total Gain vs. Initial / Stock** | **`+135.2%` / `+94.3%`** | **`+123.1%` / `+91.0%`** | **`+227.7%` / `+56.6%`** | **`+96.3%`** | — | — | **`+139.3%` / `+116.5%`** | **Zero quality regression (`100%` STEM/Tools/JSON/LC/Vis)** |

<details>
<summary><b>Full 16-Stage Optimization Timeline (Every Intermediate Milestone)</b></summary>

| Stage / Configuration | B=1 Stoch `max` (`temp=1.0`) | B=1 Greedy `max` (`temp=0.0`) | `B=4` | `B=8` | `B=16` | `B=32` | Prefill (`3.9K` tok) | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Initial baseline (`0db391ee`, `drafts=3`) | `71.06 tok/s` | `85.23 tok/s` | `88.11` | — | — | — | `2,487` | 5/5 |
| Round 1 tuned (`0db391ee`, `drafts=1`, MTU 9000) | `82.55 tok/s` | `92.89 tok/s` | `178.47` | — | — | — | `2,598` | 5/5 |
| Stock upstream `55b0a630` (`--spec auto`) | `86.03 tok/s` | `99.56 tok/s` | `184.41` | `194.2` | — | — | `2,749` | 5/5 |
| **Lossless Trunk Mode** (`GDP=0, SH=0` + NVFP4 MTP + `T<=32` conc + dyn MTP) | **`99.33 tok/s`** | **`113.57 tok/s`** | **`207.5`** | **`278.2`** | **`362.5`** | **`541.3`** | **`2,832`** | **49/50 GSM8K · 156/174 · 6/6 byte-exact** |
| **v2 Winner (`55b0a630` + patches 1–4)** | `114.1 tok/s` | `125.7 tok/s` | `219.9` | `282.4` | `361.2` | `541.3` | `2,994` | 49/50 GSM8K · 157/174 (90.2%) · 8/8 E2E |
| **Rebased `e51828e9` + patches 1–4 (`nomtp=4`)** | `116.5 tok/s` | `130.4 tok/s` | `222.9` | `281.6` | `412.7` | `605.3` | `5,163` | 5/5 A/B · 5/5 needles |
| `e51828e9` + patches 1–6 (`64K` shortlist + `LBF12` + `nomtp=17`, `SPARSE_W2=0` ctrl) | `126.7–128.2 tok/s` | `145.6–145.8 tok/s` | `214–216` | `285–290` | `388.9` | `547.2` | `5,166–5,253` | 9/9 E2E · 5/5 A/B · 0.0f LBF12 |
| `e51828e9` + patches 1–7 (`+Sparse-W2`) | `132.1–133.9 tok/s` | `157.6–158.2 tok/s` | `246.6–248.2` | `336.7–344.1` | `451.0` | `650.5` | `5,196–5,286` | 9/9 E2E · 5/5 A/B · 4/4 needles |
| `e51828e9` + patches 1–8 (`+Q6 lm_head/DSA/DenseFFN` + `nomtp=16`, EMA dyn MTP) | `140.1–141.4 tok/s` | `153.9–158.2 tok/s` | `243.2–248.2` | `338.5–344.1` | `469.7` | `651.7` | `5,191–5,286` *(up to `6,145` @ 32K)* | 156/174 (89.66%) · 9/9 E2E · 5/5 A/B · 4/4 needles |
| `e51828e9` + patches 1–9 (`+Windowed Dynamic MTP`) | `141.0–145.2 tok/s` *(4-prompt: `144.2`)* | `160.0–160.9 tok/s` | `244.7–249.2` | `332.8–344.1` | `469.7` | `651.7` | `5,228–5,331` *(up to `6,174` @ 32K)* | `156/174 (89.66%)` · 9/9 E2E · 5/5 A/B |
| `e51828e9` + patches 1–10 (`kernel 6.17` / `driver 580.173`) | `147.0–151.4 tok/s` *(4-prompt: `150.0`)* | `159.9–162.6 tok/s` | `241.1–245.2` | `338.3–346.0` | `469.7` | `651.7` | `5,191–5,331` *(up to `6,174` @ 32K)* | `160/174 (91.95%)` · 9/9 E2E · 5/5 A/B |
| `e51828e9` + patches 1–10 + `kernel 7.0.0-1027` / `driver 580.196.07` | `154.5–161.8 tok/s` *(4-prompt: `160.5`)* | `170.0–170.8 tok/s` | `259.5–269.3` | `360.8–362.2` | `473.0` | `683.2` | `5,083–5,267` *(up to `6,122` @ 32K)* | `160/174 (91.95%)` · 9/9 E2E · 5/5 A/B |
| `e51828e9` + patches 1–12 (`+MXFP4-S2` + `+PromptLookup`) | `152.7–156.8 tok/s` | `166.5–170+ tok/s` *(copy-heavy: `227–264 tok/s`)* | `251.0–257.3` | `347.2–355.4` | `473.0+` | `683.2+` | `5,264` *(up to `6,122` @ 32K)* | `156–160/174` · `30/30` STEM · 9/9 E2E |
| `e51828e9` + patches 1–13 (`+MTP Draft Temp Cal`) | `154.3–156.2 tok/s` *(36p unseen: `+3.0%`)* | `166.8–170+ tok/s` *(copy: `232.0 tok/s`)* | `249.5–256.0` | `347.7–355.9` | `473.0+` | `683.2+` | `5,101–5,264` *(up to `6,171` @ 32K)* | `156–160/174` · `16/30` det py · 9/9 E2E |
| `e51828e9` + patches 1–17 (`+W2-S2` + `KL-Arb Q6` + `Q2-128` + `SAM`) | `155.4–158.5 tok/s` *(`st_sps: 84.6/s`)* | `173.9 tok/s` *(code-copy: `266.9 tok/s`)* | `251.3–255.1` | `362.7` | `473.0+` | `683.2+` | `5,208` *(up to `6,083` @ 16K)* | `18/30` det py · `47/50` math · 9/9 E2E · `-0.89 GiB/rank` |
| `e51828e9` + patches 1–19 (`+SAM k=15` + `draft min_p` + `Bit-Exact Prefill CUDA`) | `156.9–158.4 tok/s` *(`acc_len: 1.864`, `math: 203.6`)* | `180.4–180.9 tok/s` *(copy/edit: `320.1–428.0 tok/s`)* | `257.9–262.5` | `363.1–368.0` | `473.0+` | `683.2+` | `5,885` *(up to `6,670` @ 32K, `6,426` @ 64K; 4/4 needles)* | `160/174 (91.95%)` · 9/9 E2E · 26/26 GPU |
| **Current Default (`e51828e9` + patches 1–20: `+Q2 MMA m16n8k16` + `+Sparse-W2 Batch=6` + `+Main Stream Prio`)** | **`159.4–167.2 tok/s`** *(`acc_len: 1.910`, `math: 213.1`)* | **`189.7–190.2 tok/s`** *(copy/edit: **`315–428 tok/s`**)* | **`287.6–288.8`** | **`381.1–388.7`** | **`520.8`** | **`755.3`** | **`5,952`** *(up to **`6,724`** @ 32K, **`6,481`** @ 64K; 4/4 needles)* | **`156–160/174` · `30/30` det py parity (`+5.5%` faster) · `100%` STEM/tools/JSON/LC/vis · 9/9 E2E** |

</details>

---

## Verified Quality & Reliability

Speed only matters if outputs stay trustworthy in production. Every promoted optimization passed strict multi-benchmark verification with **zero regression** — and our exact-`BF16` vocabulary rescoring + KL-Arbitrage `Q6` protection actually pushed accuracy **above** stock MXFP8:

| Evaluation Gate | Exact MXFP8 Trunk (`Lossless Mode`) | **Current Default (21-Patch Recipe)** |
|---|---:|---:|
| **GPU Superkernel Unit Suite** (`./build/tests/test_superkernels`) | `24/24 PASS` | **`26/26 PASS`** (`q2_mma_diff = 1.9e-6`, `kernel_vs_deq = 6.7e-8`, `0.0f` `MXFP4-S2`/`Batch=6` & `LBF12` parity) |
| **End-to-End API Suite** (`scripts/e2e_verify.py`) | `9/9 PASS` | **`9/9 PASS`** (streaming, reasoning, tools, JSON schema, Pixtral vision, sparse DSA needle, radix prefix cache, `B=4`, `tool_choice: none`) · plus **`8/8`** `prestonlogan` `tools/check.py` |
| **4,096-Token Repetition-Loop Gate** (`eval_kl_and_loops.py`, `temp=1.0, min_p=0.005`) | — | **`12/12 PASS (0 loops / 49,152 tok)`** (`271.1 tok/s` sustained `B=4`, `max12 <= 2`) · plus **`177.6 tok/s`** `bench_agent.py` (`8/8` tools, `0` deg) & **`326.3 tok/s`** `bench_extra.py edit` (`8/8` correct) |
| **GSM8K-50** (`temp=0, effort=low`) | `49/50 (98.0%)` | **`49/50 (98.0%)`** |
| **174-Task 7-Domain Eval** (`quality_eval.py --effort max`) | `156/174 (89.66%)` | **`156–160/174 (89.66–91.95%)`** *(Patch 0020 verified **30/30** det `python_code` pass/fail & **29/30** bit-exact token count vs Patch 0019 while running `+5.5%` faster)* |
| ↳ Math CoT (50) | `46/50 (92.0%)` | **`46–47/50 (92.0–94.0%)`** |
| ↳ Python Code (30) | `16/30 (53.3%)` | **`16–19/30 (53.3–63.3%)`** |
| ↳ STEM & Logic (30) | `30/30 (100.0%)` | **`30/30 (100.0%)`** |
| ↳ Tool Calling (20) | `20/20 (100.0%)` | **`20/20 (100.0%)`** |
| ↳ JSON Schema (20) | `20/20 (100.0%)` | **`20/20 (100.0%)`** |
| ↳ Long Context up to 65K (12) | `12/12 (100.0%)` | **`12/12 (100.0%)`** |
| ↳ Pixtral 30L Vision (12) | `12/12 (100.0%)` | **`12/12 (100.0%)`** |
| **Byte-Exact Greedy Parity** (`NVFP4 draft=1` vs `0`) | `6/6` (100% byte-identical) | — |

Raw JSON logs for every milestone and quality run are included in [`benchmarks/`](benchmarks/).

---

## Under the Hood: Why This Recipe Is So Fast

DGX Spark's GB10 is a memory-bandwidth-bound machine during decode and a Tensor Core powerhouse during prefill. Rather than blunt global quantization, our 20 patches attack every bottleneck across five engineering pillars:

1. **Precision Where It Matters, Speed Everywhere Else** *(Patches `0001`, `0008`, `0010`, `0015`, `0016`, `0020`)*
   - Screens the 262K vocabulary at 2.5 bits/weight via a **`m16n8k16` FP16 Tensor Core MMA screen** (scoring up to 8 tokens simultaneously, `2.9×` faster than SIMT at `T=8` and enabling `Q2` up to `T=16`), then rescores the top 128 candidates in **exact `BF16` (`0.0000` logit error)** — boosting both single-user and multi-user throughput.
   - Protects the 4 Dense FFNs, 8 SparseMQA attention layers, 32 `GDP wo` projections, and top-4 high-crest MoE shared experts with **`Q6` (`INT6`)** — delivering **11–21% lower quantization error than OCP MXFP8** while reading 24% less DRAM.
   - Uses load-time 7-step **MSE-optimal range-clipped NVFP4** on bandwidth-bound decode projections (`T <= 4`), automatically handing off to native Blackwell MXFP8 Tensor Cores for larger batches and prefill.
2. **100% Bit-Exact Bandwidth & Sparsity Exploitation** *(Patches `0006`, `0007`, `0011`, `0014`, `0020`)*
   - Exploits Mistral 5 Nano's natural **85.6% exact-zero clamped-ReLU² activation sparsity** plus statically dead neurons and **6-wide software-pipelined column loads (`Batch=6`)** to slash routed MoE `W2` decode latency with zero approximation.
   - Compresses BF16 MoE latent weights via **0-ULP `LBF12` packing** (`-23.4%` DRAM traffic) and packs `W1`/`W2` `UE8M0` scales with bit-exact **`MXFP4-S2`** (saving **`1.02 GiB`** total VRAM while raising step rates).
3. **Lossless Adaptive Drafting & `O(1)` Suffix-Automaton Copy Bursts** *(Patches `0004`, `0005`, `0009`, `0012`, `0013`, `0017`, `0018`)*
   - Combines exact **Block Verification**, a **TP-balanced 64K Tekken shortlist** (`4×` smaller draft `lm_head`), **windowed dynamic MTP depth**, and **temperature/min-p calibrated draft proposals** (`0.0000` KL) to maximize accepted tokens per step.
   - Replaces bounded hash-probe prompt lookup with an **`O(1)` Online Suffix Automaton (`SAM`)** capable of **15-token (`k=15`) lossless copy bursts** — catapulting code edits and JSON refactoring to **`315–428 tok/s`**.
4. **No Concurrency Cliffs & 90–93% Bandwidth-Saturated Prefill** *(Patches `0002`, `0019`, `0020`)*
   - Raises grouped MoE decode and pipelined RDMA WideRes AllReduce from `T=8 → 32`, gives the latency-critical GDP/DSA + RoCEv2 main stream high CUDA priority (`CHONKENGINE_MAIN_STREAM_PRIO=1`), and tunes auto-nomtp (`B >= 16`) to unlock smooth multi-user scaling up to `B=32` (`755.3 tok/s`).
   - Adds three 100% bit-exact prefill CUDA kernels — fused GDP `conv1d + SiLU`, `K=128` double-buffered W4A8 MoE prefill, and multi-page FP8 MMA DSA scoring — lifting live prefill **`+8.7%` to `+13.0%`** across `4K–69K` contexts (up to **`6,724 tok/s`**).
5. **Production-Hardened Dual-Spark Operations** *(Patch `0003`, [`tune-host.sh`](tune-host.sh), [`start.sh`](start.sh))*
   - Automatically configures 200GbE MTU 9000, big-core Cortex-X925 pinning, persistent UMA compaction hygiene, live RoCEv2 GID discovery, and OpenAI/Moss `reasoning_effort` ergonomics.

---

## Complete Technical Reference

Everything below is preserved verbatim for systems engineers, contributors, and teams auditing every change before production rollout.

<details>
<summary><b>All 28 Surgical Patches (Full Technical Manifest)</b></summary>

Built on top of [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (pinned to `e51828e9` — Wave-1/Wave-2 GB10 Tensor Core DSA/GDP/indexer, `ldmatrix_x4`/small-M MXFP8, HFMA2 MoE decode, fused TP=2 MTP AllReduce, early RoCEv2 overlap, `malloc_trim`, and `tool_choice: "none"` fix), plus twenty surgical, cleanly tested patches (inspired in part by [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)'s selective 4-bit MSE-clipping study, [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)'s lossless shortlist & bit-exact packed BF16 ideas, [`myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe`](https://github.com/myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe)'s windowed dynamic draft-depth policy & DGX Spark UMA host hygiene, [`sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark) / [`dilolabs/nosia-nano`](https://github.com/dilolabs/nosia-nano)'s Tensor Core `m16n8k16` coarse-to-fine `lm_head` screening & batched sparse MoE column loads, and [`andginja/spark.cu`](https://github.com/andginja/spark.cu)'s bit-exact `MXFP4-S2` `W1`/`W2` scale packing, KL-arbitrage Q6 protection, and `O(1)` Online Suffix Automaton):

1. **[`patches/0001-nvfp4-mse-clipped-mtp-and-selective-trunk.patch`](patches/0001-nvfp4-mse-clipped-mtp-and-selective-trunk.patch)**:
   - Bandwidth-saturated **MSE-optimal block-16 range-clipped NVFP4** (`E2M1` + block-16 `FP8 E4M3` scales + per-row `FP32` global scale, searching 7 shrink factors per block at load time — cutting quantization MSE by 18%, `rel_l2: 0.0970 → 0.0879`, `kernel_vs_deq = 6.7e-8`).
   - Applied to **MTP draft `lm_head`** (`1.819 ms → 0.972 ms` = `233.5 GB/s`, 96% of GB10 peak), **MTP draft layer dense projections**, **32 GDP projections**, and **28 MoE shared experts** for bandwidth-bound decode (`T <= 8`, automatic MXFP8 Tensor Core fallback for `T > 8` and prefill).
   - Keeps **all 8 SparseMQA attention layers**, **all 4 early Dense FFNs**, **all 28 MoE latent projections & routers (`down_proj`/`up_proj`/`gate`)**, and **target `lm_head`** in exact MXFP8 / BF16.
   - Pure **100% lossless trunk mode** is one env toggle away (`CHONKENGINE_NVFP4_GDP=0 CHONKENGINE_NVFP4_SHARED=0` → `99.3 tok/s` stoch / `113.6 tok/s` greedy / `541 tok/s` `B=32`, `6/6` byte-exact greedy parity).
2. **[`patches/0002-concurrency-moe32-wideres32-dynamic-mtp.patch`](patches/0002-concurrency-moe32-wideres32-dynamic-mtp.patch)**:
   - Eliminates the double `T > 8` concurrency cliff by raising `kMoeDecodeMaxTokens` from `8 → 32` (strided `moe_group_decode_kernel`, zero-padding exact-BF16 W4A16 grouped MoE decode up to `T = 32`) and `kWrLowLatencyMaxT` from `8 → 32` (`256 KiB` pipelined RDMA WideRes AllReduce).
   - Adds **per-request exact-MLE EMA dynamic MTP depth** (`k ∈ {1, 2, 3}` adapting smoothly per request between prose, code, and math) and configurable **auto-nomtp** (patch fallback `B >= 4`; tuned to `CHONKENGINE_AUTO_NOMTP_MIN_B=16` in [`start.sh`](start.sh) for peak `B=4..16` throughput).
3. **[`patches/0003-reasoning-effort-aliases-and-default-max.patch`](patches/0003-reasoning-effort-aliases-and-default-max.patch)**:
   - Maps OpenAI / Moss `reasoning_effort` values (`xhigh → max`, `medium → high`, `minimal/off/none → low`) and defaults omitted `reasoning_effort` to `CHONKENGINE_DEFAULT_REASONING_EFFORT` (`max`).
4. **[`patches/0004-block-verification-dyn-greedy-and-prefill4k.patch`](patches/0004-block-verification-dyn-greedy-and-prefill4k.patch)**:
   - Adds exact lossless **Block Verification** (`CHONKENGINE_BLOCK_VERIFY=1`), dynamic per-request MTP depth for greedy decode (`CHONKENGINE_DYN_GREEDY=1`), and `64 MiB` RDMA large slots (`kTrailerBytesBits=27`) enabling `4096`-token prefill chunks.
5. **[`patches/0005-lossless-mtp-shortlist.patch`](patches/0005-lossless-mtp-shortlist.patch)**:
   - **100% lossless TP-balanced 64K MTP draft `lm_head` shortlist** (`CHONKENGINE_MTP_SHORTLIST=65536`): Tekken v15 orders all 1,000 specials, 256 raw bytes, and the top 64,280 frequency-ranked BPE merges in `[0..65535]`. Splitting `[0..32767]` on rank 0 and `[32768..65535]` on rank 1 cuts draft `lm_head` DRAM reads by **4×** (`227 → 56.6 MB/rank`, `0.97 → ~0.24 ms/draft`) with zero `id_map` indirection while target `lm_head` still verifies against the full 262,144 vocab.
6. **[`patches/0006-bit-exact-lbf12-bf16-gemv.patch`](patches/0006-bit-exact-lbf12-bf16-gemv.patch)**:
   - **100% bit-exact (`0.0f` / 0-ULP `memcmp == 0`) LBF12 packed BF16 GEMV** (`CHONKENGINE_LBF12=1`) for all 28 MoE + MTP `gate`, `down_proj`, and `up_proj` matrices (`T <= 16`). Packs sign+mantissa (`8b`) + block-32 4-bit exponent delta (`4b`) + `e_base` (`0.25b`) = **12.25 bits/wt** (**23.4% less DRAM traffic** on `99.74%` of blocks, exact raw BF16 fallback on the remaining `0.26%`).
7. **[`patches/0007-bit-exact-sparse-w2-decode.patch`](patches/0007-bit-exact-sparse-w2-decode.patch)**:
   - **100% lossless runtime activation-sparse MXFP4 `W2` decode** (`CHONKENGINE_SPARSE_W2=1`, `CHONKENGINE_SPARSE_W2_MAX_CNT=32`) exploiting Mistral 5 Nano's natural **85.6% exact-zero clamped-ReLU² activation sparsity** plus load-time static exact-zero `W2` column masking (`w2_live_mask`, covering the 2.09% statically dead neurons across all 29 MoE layers).
   - Builds a decode-only bit-exact column-major `w2_col` + `w2_col_scale` shadow copy at load time (`+11.55 GiB/rank`, preserving full 1M context / 52,103 KV pages / 1,806 GDP checkpoints and `28.4 GiB` free OS headroom) while leaving native Blackwell `mxf8f6f4` Tensor Core prefill (`5.1–6.1K tok/s`) 100% untouched.
   - Emits a 256-byte/pair `act_mask` inside `moe_up_decode` and runs a coalesced `8d/8w` (`128 B`/warp, 4× `HFMA2`) column-sparse kernel that cuts routed `W2` decode latency by **38–45%** on GB10 (`FUSED_RUN_TRUNK`: `11.67 → 10.83 ms` @ `T=1`, `15.62 → 14.40 ms` @ `T=4`, `32.42 → 28.26 ms` @ `T=16`), delivering **`+5.7%` `B=1` stoch / `+8.5%` `B=1` greedy / `+16–20.6%` `B=4..32`** in same-binary A/B.
8. **[`patches/0008-q6-int6-higher-accuracy-lm-head-and-trunk.patch`](patches/0008-q6-int6-higher-accuracy-lm-head-and-trunk.patch)**:
   - **Block-32 symmetric `Q6` (`INT6`, `6.25 bits/wt`: `lo4` + `hi2` + `FP8 E4M3FN` block-32 scale + `FP32` row scale)** for **target `lm_head`** (`CHONKENGINE_Q6_LM_HEAD=1`), **4 Dense FFNs**, and **8 DSA layers** (`CHONKENGINE_Q6_TRUNK=1`, `CHONKENGINE_Q6_MAX_T=4`; automatic MXFP8 Tensor Core fallback for `T > 4` and prefill).
   - Achieves **11–21% *lower* quantization error than OCP MXFP8 `E4M3`** on real NemoChonk checkpoint tensors (`output.weight`: `rel_l2 = 0.0237` vs `0.0267`; DSA `wq`/`wo`: `0.0219` vs `0.0268`; synthetic `test_q6_linear`: `0.0216` vs `0.0273`) while cutting DRAM reads by **24.2%** (`1.21×–1.25×` faster on GB10 at `T <= 4`, only `+0.53 GiB/rank`).
   - Pushes live `B=1` stochastic `max` past **`141 tok/s`** (`math: 180.5 tok/s`, `prose: 120.7 tok/s`, `code: 124.5 tok/s`) with slightly **higher** MTP acceptance (`1.661 → 1.690` accept length) and **156/174 (89.66%)** on the full 7-domain eval (exact match to the MXFP8 lossless baseline, `47/50` Math CoT, `100%` on tools/JSON/long-context/vision).
9. **[`patches/0009-windowed-dynamic-mtp-policy.patch`](patches/0009-windowed-dynamic-mtp-policy.patch)**:
   - **100% lossless sliding-window two-tier promote/demote dynamic MTP depth policy** (`CHONKENGINE_DYN_POLICY=mbx`, default `window=32`, `min_eval=8`, `promote=0.70/0.60`, `demote=0.35/0.25`, capped at `k ∈ {1, 2, 3}`; set `CHONKENGINE_DYN_POLICY=ema` to revert to the prior EMA policy).
   - Replaces the overly conservative EMA `k=2 → 3` threshold that previously held greedy code and structured/math stretches at `k=1..2`. In same-binary A/B sweeps across `ab_bench.py` and `ab_myllmbox.py`, raises **`B=1` greedy `max` from `153.9 → 160.3 tok/s` (`+4.1%`, with `code_max_greedy` jumping `+9.8%` from `132.3 → 145.6 tok/s`)** and **`B=1` stochastic `max` (`code/math/prose/json`) from `136.7 → 141.0–144.2 tok/s` (`+3.1–5.5%`, `ab_bench.py` up to `145.2 tok/s`, `math: 186–191.6 tok/s`, `json: 149.1 tok/s`)** with zero impact on weights, kernels, or target distribution (`9/9` E2E, `5/5` A/B).
10. **[`patches/0010-q2-screen-exact-bf16-lm-head.patch`](patches/0010-q2-screen-exact-bf16-lm-head.patch)**:
    - **Group-64 asymmetric MSE-clipped 2-bit (`2.5 bits/wt`) coarse screen + exact stock `BF16` rescore** (`CHONKENGINE_Q2_LM_HEAD=1`, `CHONKENGINE_Q2_LM_HEAD_BF16=1`, `CHONKENGINE_Q2_LM_HEAD_MAX_T=4`, `CHONKENGINE_Q2_LM_HEAD_MARGIN=10.0`) on **target `lm_head`**, paired with **`CHONKENGINE_NVFP4_TRUNK_MAX_T=4`** (promoting `T=5..8` GDP + Shared Experts from SIMT NVFP4 to faster, exact MXFP8 Tensor Cores).
    - Packed `__hfma2` (`0x64006400u` bit-unpack) screens all `131,072` per-rank vocab rows in `~126 MB/rank`, an adaptive L2 histogram collects up to `1,024` candidates within `10.0` logits of `row_max` (silencing un-rescored tail rows when no grammar bitmask is active), and a warp-coalesced rescore kernel computes **exact `BF16` logits (`0.0000` quantization error)** on only the collected candidates — running **`1.83×–2.19×` faster than Q6** and **`2.29×–2.81×` faster than MXFP8** (`[131072×3072]`: `T=1: 599 us` vs `1,313 us` Q6 / `1,684 us` MXFP8; `T=4: 678 us` vs `1,242 us` Q6 / `1,552 us` MXFP8; `top20_exact_diff = 1.9e-6`).
    - Pushes live **`B=1` stochastic `max` past `150 tok/s`** (`ab_myllmbox.py`: **`151.1–151.4 tok/s`** 3-prompt / **`149.9–150.0 tok/s`** 4-prompt, **`+4.0–6.2%`** vs Patch 0009, `math: 194.1–194.7`, `prose: 127.5–127.7` `+10.5%`, `code: 131.7`, `B=8: up to 346.0 tok/s`; `ab_bench.py`: **`147.0 tok/s`** vs `141.4` baseline) while raising the full **174-task 7-domain eval to an all-time high `160/174 (91.95%)`** (`+4` tasks / `+2.3 pp` over the exact MXFP8 baseline `156/174`, Python Code `16/30 → 19/30`, `100%` on STEM/tools/JSON/long-context/vision).
11. **[`patches/0011-mxfp4-s2-bit-exact-w1-scales.patch`](patches/0011-mxfp4-s2-bit-exact-w1-scales.patch)**:
    - **100% bit-exact (`0.0f` / `0.00000` KL, zero disk files) `MXFP4-S2` 2-bit relative `UE8M0` `W1` scale packing** (`CHONKENGINE_W1_SCALE_S2=1`, inspired by MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu)).
    - Exploits the empirical distribution of Mistral 5 Nano's routed MoE `W1` scales (`99.9918%` of rows have per-row `UE8M0` exponent span `≤ 3`): packs each row's 24 scale bytes into **one `uint64_t`** (`bits[0..7]=min_exp`, `bits[8..55]=24×2-bit deltas`, `bit 56=exact fallback` to raw `w1_scale` for `span > 3` outlier rows; `+0.23 GiB/rank`), loaded via a single coalesced 4-lane warp read (`__shfl_sync` broadcast) instead of 3× scalar `ld.global.u8` per lane inside `moe_up_decode_m1_kernel` and `moe_up_grouped_tile`.
    - Verified `0.0f` bit-exact across `M=1,4` including forced `span > 3` outliers (`test_moe_w1_scale_s2`, **26/26 GPU superkernel tests PASS**, `9/9` E2E PASS, `159–160/174` quality). In same-session back-to-back A/B on bit-exact trajectories (`steps = [487,268,534,398]/[423,289]` identical), lifts **`B=1` stoch `153.9 → 156.1` (`+1.43%`, up to `86.4 st/s`)**, **`B=1` greedy `162.6 → 164.8` (`+1.33%`)**, and **`B=4..8` up to `+2.7–4.3%`** (`246.7 → 257.3` `B=4`, `345.9 → 355.4` `B=8`).
12. **[`patches/0012-prompt-lookup-observe-temp-aware.patch`](patches/0012-prompt-lookup-observe-temp-aware.patch)**:
    - **100% lossless (`0.0000` KL) `PromptLookup` / CopyDrafter fix + temperature-aware threshold** (`CHONKENGINE_LOOKUP_TUNE=1`).
    - Fixes an upstream `chonkengine` bug where `PromptLookup::observe()` was never called in `engine.cpp`, leaving `estimates_` permanently `{0,0}` and requiring 79 consecutive identical tokens before `kConfident=0.96` ever triggered (`chonkengine_lookup_rounds_total = 0` across 38,228 verify calls).
    - Calls `req.lookup->observe(round_toks)` on every decode step, adds a temperature-aware confidence threshold (`0.85` for greedy `temp <= 0.1`, `0.93` for stochastic `temp > 0.1`, `kMatchFloor=6`, `kMatchWeight=2.0`, `kPriorMisses=2.0`), and sets TP-safe `e.max_valid_drafts = 1` on `picked_lookup` rounds (serialized from Rank 0 to Rank 1 so both ranks run `depth=1` instead of `3` for MTP KV refresh during lookup streaks).
    - In clean same-binary A/B (`0` vs `1`), delivers **`+15.8%`** on copy-heavy JSON edits (`json_copy_low: 228.1 → 264.2 tok/s`), **`+8.1%`** on `effort=max` JSON edits (`188.9 → 204.2 tok/s`, up to `227.1` isolated), **`+5.4%`** on `effort=max` C++ refactoring (`136.0 → 143.3 tok/s`, `85.8–86.3%` lookup acceptance), and **`+4.2%`** on cold `code_max_greedy` (`145.5 → 151.6 tok/s`, `acc_len: 1.813 → 1.894`), while staying dead-even on cold stochastic prompts (`152.7–156.8 tok/s`).
13. **[`patches/0013-mtp-draft-temp-calibration.patch`](patches/0013-mtp-draft-temp-calibration.patch)**:
    - **100% lossless (`0.0000` KL, `0 B` VRAM, `0.000 ms` compute overhead) temperature-calibrated MTP draft proposal scaling** (`CHONKENGINE_MTP_DRAFT_TEMP_SCALE=1.50`).
    - MSE-clipped NVFP4 draft `lm_head` + NVFP4 MTP layer attenuate draft logit variance, and target `min_p=0.005` truncates low-probability tail tokens. Dividing ONLY the draft proposal temperature (`mtp_in_host_->cfg.temperature /= 1.50` when `temp > 0`; greedy `temp <= 0` 100% untouched) concentrates draft draws onto the surviving high-probability trunk modes while target Leviathan + Block Verification remains mathematically exact (`0.0000` KL).
    - In same-binary back-to-back A/B (`1.00` vs `1.50`), lifts **36-prompt unseen `B=1` stochastic (`18,432` tok)** from **`140.07 → 144.21 tok/s` (`+2.96%`, `acc_len: 1.716 → 1.829` `+6.59%`, `-666` fewer verify steps)**, lifts `ab_myllmbox` `stoch_4_avg` **`153.74 → 156.18 tok/s` (`+1.59%`)**, lifts `B=8` **`343.2 → 355.9 tok/s` (`+3.7%`)**, and preserves **100.000% bit-exact greedy parity** (`2,870 == 2,870` steps, `acc 2.141 == 2.141`).
14. **[`patches/0014-mxfp4-s2-bit-exact-w2-scales.patch`](patches/0014-mxfp4-s2-bit-exact-w2-scales.patch)**:
    - **100% bit-exact (`0.0f` / `0-KL`) `MXFP4-S2` 2-bit relative `UE8M0` packing on column-major `w2_col_scale`** (`CHONKENGINE_W2_SCALE_S2=1`, adapted from MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu)). Packs 4 `k_blocks` of `w2_col_scale` per byte relative to per-`(expert, latent)` `min_exp` (`255` sentinel exact fallback to `w2_scale` for `span > 3`), verified `0.0f` bit-exact in `test_moe_w2_col_s2`.
    - Saves **`-511 MiB/rank` (`-1.02 GiB` total)** VRAM, cuts deterministic `B=1` `python_code` wall time **`-5.3%`** (`145.3 → 137.6 s`, `17/30` vs `16/30`), and lifts greedy (`166.85 → 173.00 tok/s`) and `B=8` (`347.72 → 355.21 tok/s`).
15. **[`patches/0015-kl-arbitrage-q6-gdp-wo-shared-w1.patch`](patches/0015-kl-arbitrage-q6-gdp-wo-shared-w1.patch)**:
    - **KL-Arbitrage Q6 protection** (`CHONKENGINE_KL_ARB=1`, inspired by [`andginja/spark.cu`](https://github.com/andginja/spark.cu)): upgrades the 32 `GDP wo` output projections and the top-4 high-crest MoE `shared_w1` layers (`L09, L45, L64, L66`) from NVFP4 → higher-fidelity Q6 (`+115 MiB/rank`, net `-0.89 GiB/rank` still saved alongside Patch 0014).
    - Raises deterministic `B=1` `python_code` quality **`16/30 → 18/30` (`+6.7%`)** while cutting wall time **`-8.7%`** (`145.3 → 132.6 s`) and lifting `B=8` (`347.7 → 362.7 tok/s`).
16. **[`patches/0016-q2-max-cands-128-and-warm-sparse-prefill.patch`](patches/0016-q2-max-cands-128-and-warm-sparse-prefill.patch)**:
    - Tightens `Q2`→exact-`BF16` `lm_head` candidate collection from `1024 → 128` (`CHONKENGINE_Q2_MAX_CANDS=128`, verified **30/30 token-for-token bit-exact** on deterministic `python_code`, `+1.0–1.3%` on `B=4`/`B=8`), enables bit-exact sparse MoE decode for short warm-suffix prefills `T <= 32` (`CHONKENGINE_MOE_PREFILL_SPARSE_MAX_T=32`, `-7.2%` TTFT at `T~19`), and fixes `nvfp4_gemv_kernel`'s `x_small` guard (`Tokens <= 2`).
17. **[`patches/0017-online-suffix-automaton-lookup.patch`](patches/0017-online-suffix-automaton-lookup.patch)**:
    - **`O(1)` amortized Online Suffix Automaton (`SAM`)** inside `PromptLookup` (`CHONKENGINE_SAM_LOOKUP=1`, ported from MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu)`/src/suffix_automaton.hpp`), replacing bounded 64-probe `{8, 4, 2}` hash chains with exact longest-suffix matching at **0.0000 KL**.
    - Lifts long-context C++ code copy/refactoring **`+15.0%`** (`232.0 → 266.9 tok/s`, `4.51 → 5.66 tok/step`) and `B=4..8` `+1.2%` with zero quality loss.
18. **[`patches/0018-sam-k15-copy-and-draft-min-p.patch`](patches/0018-sam-k15-copy-and-draft-min-p.patch)**:
    - **100% lossless (`0.0000` KL) `k=15` confident SAM copy drafting (`B=1`) + draft-only `CHONKENGINE_MTP_DRAFT_MIN_P=0.05`**.
    - Raises `dims::kMaxStepTokens` / `kMaxGraphWidth` from `8 → 16` (`CHONKENGINE_LOOKUP_MAX_K=15`, strictly guarded to `B == 1` with `kMaxBatchTokens = 256` kept unchanged for zero VRAM bloat and compact CUDA graph buckets `{1..8, 12, 16}`), unlocking `11`-token (`match_len >= 12`) and `15`-token (`match_len >= 18`) bursts on proven copy/edit streaks.
    - Adds `CHONKENGINE_MTP_DRAFT_MIN_P=0.05` alongside Patch `0013`'s `1.50` draft temperature scaling (`+0.47%` on 36-prompt unseen stochastic, `0.0000` KL, greedy untouched).
    - In clean same-binary A/B (`SAM=0, k=7` vs `SAM=1, k=15`), lifts copy/edit/refactor aggregate **`+30.0%`** (`245.0 → 318.6 tok/s`; up to **`320.1 tok/s`** aggregate and **`428.0 tok/s`** on `json_edit_low_g` / **`386.2 tok/s`** `json_edit_low_s` on the full 19-patch stack) with zero cold regression (`171.3 → 174.5 tok/s`).
19. **[`patches/0019-bit-exact-prefill-cuda-kernels.patch`](patches/0019-bit-exact-prefill-cuda-kernels.patch)**:
    - **Three 100% bit-exact prefill CUDA kernel optimizations** (`CHONKENGINE_GDP_FUSED_CONV=1`, `CHONKENGINE_MOE_PREFILL_K128=1`, `CHONKENGINE_DSA_FAST=1`, verified bit-exact in `test_superkernels`):
      - **Fused GDP `conv1d + SiLU` inside `gdp_chunk_wy_prep_kernel`**: computes the 4-tap causal conv1d + SiLU on-the-fly via a per-lane 3-tap register sliding window (`0.0` diff vs unfused), eliminating the intermediate `conv_out` DRAM pass (`+1.3–1.4%` live prefill across `16K–64K`).
      - **`K=128` 2-stage double-buffered W4A8 MoE prefill (`moe_prefill_up_w4a8_k128_kernel` + `moe_prefill_down_w4a8_k128_kernel`)**: doubles contiguous weight-row fetch (`32B → 64B`), fetches full `128B` activation cache lines, halves K-loop iterations/barriers/scale loads (`uint32_t` ×4), and achieves `90–93%` of GB10 peak LPDDR5X bandwidth (`199.5 → 139.1 ms` `1.43×` @ `T=2048`, `208.8 → 160.0 ms` `1.30×` @ `T=4096`, identical `rel_l2 = 0.0485156` to 7 decimals).
      - **Multi-page FP8 MMA DSA scorer (`kPagesPerCta=8`) + 2-pass `float4` 2-copy direct-atomic SMEM-capture radix top-k + `20 MiB` GB10 L2 slab**: keeps `Q` resident in SMEM across 8 pages (`8×` less `Q` traffic), eliminates Pass 3 DRAM scan with bit-exact ascending top-2048 order, and aligns 64K slabs to exact `64`-row MMA tiles (`92.0 → 64.6 ms` `1.43×` @ 32K, `255.8 → 186.7 ms` `1.37×` @ 64K).
    - Delivers **`+8.7%` to `+13.0%` faster live end-to-end prefill** across all context lengths (`3.9K: 5,208 → 5,885`, `4.4K: 5,106 → 5,730`, `17.4K: 6,075 → 6,633`, `34.7K: 6,137 → 6,670`, `69.2K: 5,769 → 6,426 tok/s`, **`-1.22 s`** off 64K TTFT, `needle=True` on all).
20. **[`patches/0020-q2-mma-sparse-w2-batch6-main-prio.patch`](patches/0020-q2-mma-sparse-w2-batch6-main-prio.patch)**:
    - **Three 100% zero-quality-loss kernel & runtime upgrades** (zero extra VRAM, inspired by [`sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark) and A/B-isolated on live dual Sparks):
      - **`m16n8k16` FP16 Tensor Core `Q2` `lm_head` screen (`CHONKENGINE_Q2_MMA=1`, `CHONKENGINE_Q2_LM_HEAD_MAX_T=16`)**: packs the 2-bit codes at load time directly into MMA tile-major layout (`quantize_bf16_to_q2_mma`, identical 9-grid MSE quantizer, `0 B` extra VRAM) and scores up to 8 tokens simultaneously per `mma.sync.aligned.m16n8k16` tile while keeping exact `BF16` rescoring (`mma_diff = 1.9e-6`). Cuts `[131072×3072]` `T=8` `lm_head` latency **`2.91×`** vs SIMT (`1,922 → 662 us`) and **`2.65×`** vs MXFP8 (`1,750 → 662 us`), allowing `Q2` to stay active through `T=16` (`B=4..16`).
      - **6-wide software-pipelined sparse `W2` column loads (`CHONKENGINE_SPARSE_W2_BATCH=6`)**: issues up to 6 independent `__ldg` (`ld_nc_u32`) non-zero `W2` column fetches back-to-back before unpacking/accumulating inside `moe_down_decode_sparse_*_s2`, saturating LPDDR5X memory-level parallelism with **`0.0f` bit-exact** accumulation order (`test_moe_w2_col_s2` PASS). Drives **`+4.1%` on `B=1` stoch (`156.98 → 163.44`)** and **`+4.1%` on `B=1` greedy (`181.01 → 188.36`)** solo!
      - **High-priority main compute stream (`CHONKENGINE_MAIN_STREAM_PRIO=1`)**: gives `stream_` (latency-critical GDP/DSA + RoCEv2 AllReduce) `greatest_priority` while `aux_stream_` (overlapped MoE) stays at default `0`, preventing main-stream collectives from queueing behind MoE waves (`+6.9 tok/s` on `B=4` and `+7.7 tok/s` on `B=8`, `0.0f` bit-exact).
    - Combined same-binary A/B win: **`+4.4%` `B=1` stoch (`157.0 → 164.0`, up to `167.2` final)**, **`+4.6%` `B=1` greedy (`181.0 → 189.4`, up to `190.2` final)**, **`+10.8%` `B=4` (`258.7 → 288.8`)**, **`+6.5%` `B=8` (`364.9 → 388.7`)**, **`+10.1%` `B=16` (`473.0 → 520.8`)**, and **`+10.6%` `B=32` (`683.2 → 755.3 tok/s`)**, with **30/30** deterministic `python_code` pass/fail parity (**29/30** exact token count, `-5.1%` wall time) and **9/9 E2E**.
21. **[`patches/0021-extra-batch-buckets.patch`](patches/0021-extra-batch-buckets.patch)**:
    - **100% bit-exact (`0.0f` / `0-KL`) intermediate CUDA-graph batch buckets `{3, 6, 12, 24}` (`CHONKENGINE_EXTRA_B_BUCKETS=1`) + `CHONKENGINE_AUTO_NOMTP_MIN_B=17`** in [`start.sh`](start.sh).
    - Cuts worst-case batch-padding waste across `B=1..32` in half (`50% → ≤25%`) and speeds up multi-user drain tails (`32 → 24 → 16 → 12 → 8 → 6 → 4 → 3 → 2 → 1`), delivering **`+7.1%` at `B=3` (`214.6 → 230.1 tok/s`)**, **`+7.7–9.0%` at `B=6` (`293.6 → 320.0`)**, **`+10.2–16.5%` at `B=12` (`386.6–394.4 → 434.6–450.2`)**, and **`+13.2%` at `B=24` (`527.4 → 597.3`)** in same-binary A/B.
    - Raising `CHONKENGINE_AUTO_NOMTP_MIN_B` from `16 → 17` keeps `k=1` MTP active at `B=16` (`B*T = 32`, still inside `kMoeDecodeMaxTokens=32` with Patch 0020's `SPARSE_W2_BATCH=6`), lifting **`B=16` stochastic `+1.6%` (`505.1 → 513.8 tok/s`)** and **`B=16` greedy `+8.6%` (`506.2 → 549.8 tok/s`)** with **9/9 E2E** and identical greedy step trajectories (`357`/`270`).
22. **[`patches/0022-u8-rank-l2-dsa-indexer.patch`](patches/0022-u8-rank-l2-dsa-indexer.patch)**:
    - **`u8`-rank L2-resident FP8 TC DSA Indexer + 16-copy SMEM histogram Top-2048** (`CHONKENGINE_DSA_U8=1`, `0 B` extra VRAM, adapted from MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu) v10.7; set `CHONKENGINE_DSA_U8=0` to revert to exact FP32 radix top-k).
    - Normalizes indexer head weights per query (`w_max`, strictly order-preserving) and maps FP32 scores into 256 strictly monotone log-scale `uint8_t` bins (`9.36 bins/octave` across 22 positive octaves), fitting **4× more query rows** in GB10's 20 MiB L2 score slab (`640` @ 32K, `320` @ 64K, `160` @ 128K) and cutting K-cache passes and score bandwidth by **4×**. Selects strictly ascending top-2048 indices via 16 bank-conflict-free (`16×257`) half-warp SMEM histograms + vectorized `uint4` scan + packed `(gt, eq)` block prefix sum (`0` sorting, `0` per-element atomics).
    - Cuts isolated DSA `score_topk` latency **`3.0×–3.6×`** across `35K–81K` (`35K: 3.16 → 1.05 ms`, `49K: 5.01 → 1.48 ms`, `65K: 7.24 → 2.11 ms`, `81K: 9.63 → 2.66 ms`). In clean same-binary live A/B (`0` vs `1`), lifts cold prefill across every long-context size — **`+2.8%` @ 32K (`6,720 → 6,909 tok/s`, new peak)**, **`+5.8%` @ 64K (`6,448 → 6,824 tok/s`, `-0.59 s`)**, **`+17.8%` @ 128K (`5,569 → 6,557 tok/s`, `-3.75 s`)**, and **`+57.1%` @ 256K (`3,857 → 6,060 tok/s`, `-26.09 s`)**, plus **`4,964 tok/s` @ 553K** — with **`12/12` `long_context`**, **`19/19` needles (`4K–553K`)**, **`9/9` E2E**, **`27/27` GPU superkernel tests** (`99.09–99.72%` top-2048 recall, `100%` planted needles), and bit-identical short-context decode (`steps = 456/253/502/367` & `357/270`). Also pairs `start.sh` with `choom -n 900` (from [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)) so the Linux OOM killer targets the serving binary first instead of wedging a DGX Spark under UMA pressure.

23. **[`patches/0023-sam-block-image-placeholders.patch`](patches/0023-sam-block-image-placeholders.patch)**:
    - **100% lossless (`0-KL`) Tekken image-placeholder guard in Online Suffix Automaton (`CHONKENGINE_SAM_BLOCK_IMG=1`, inspired by `prestonlogan/hibana@1316e3b45b`)**.
    - Stops `SuffixAutomaton::propose()` and `propose_from_cursor()` before proposing Tekken v15 image placeholder tokens (`[IMG]=10`, `[IMG_BREAK]=12`, `[IMG_END]=13`). On multimodal prompts where the model repeats pre-image text, eliminates wasted 0%-acceptance `[IMG]` lookup rounds (`33 → 22` drafted tokens on strict pre-image repeat repro) while keeping `9/9` E2E, `8/8` `check.py`, and `12/12` 4,096-token loop gate (`0` loops).
24. **[`patches/0024-sam-counter-predictor.patch`](patches/0024-sam-counter-predictor.patch)**:
    - **100% lossless (`0.0000` KL, `< 2 µs` CPU, `0 B` VRAM) per-request arithmetic & JSON counter pattern detector in Online Suffix Automaton (`CHONKENGINE_SAM_COUNTER=1`, adapted from MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu) `v12.0.0`)**.
    - Builds a one-time Tekken v15 `CounterTokenCodec` from `Tokenizer::decode_token_bytes` covering pure-ASCII multi-digit and zero-padded tokens (`"0".."9999"`, `"00".."09"`, `"000".."099"`) with exact right-to-left 3-digit grouping matching Tekken's `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` regex (e.g., `"8001" → "8"+"001"`). When plain SAM fails or has `< 6` match tokens on repeating records (`L ∈ [3..48]`), extrapolates linear (`n + d`) and quadratic (`n²`) numeric slots across up to 3 periods ahead and aligns draft length to efficient CUDA graph buckets (`<= 7`, `11`, `15`).
    - In same-binary live A/B (`0` vs `1`), delivers **`+29.6%`** on `bench_sam_warm_exact` C++ struct refactor (`copy: 291.7 → 377.9 tok/s`, `5.94 → 8.82 tok/step`), **`+69.4%`** on incrementing CSV records (`193.2 → 327.2 tok/s`), **`+49.6%`** on zero-padded C++ constants (`251.1 → 375.6 tok/s`), **`+20.3%`** on stochastic `temp=1.0` JSON arrays (`267.6 → 322.0 tok/s`), **`+16.5%`** on greedy JSON arrays (`282.2 → 328.9 tok/s`), and **`+16.5%`** on quadratic $n^2$ tables (`228.9 → 266.6 tok/s`), with zero cold regression (`16`-prompt unseen stochastic `effort=max`: `152.30 → 152.51 tok/s`, bit-exact greedy `357`/`270` steps, `9/9` E2E).
25. **[`patches/0025-single-w2-tma-w2col-moe-prefill.patch`](patches/0025-single-w2-tma-w2col-moe-prefill.patch)**:
    - **100% bit-exact (`rel_l2 = 0, max_abs = 0`) single-copy neuron-major `w2_col` TMA (`BM=128, BN=256, K=128`) + transposing `ldmatrix.m8n8.x4.trans` MoE prefill (`CHONKENGINE_MOE_PREFILL_W2COL=1`, `CHONKENGINE_MOE_SINGLE_W2=1`, adapted from MIT-licensed [`andginja/spark.cu`](https://github.com/andginja/spark.cu) / [`prestonlogan/hibana`](https://github.com/prestonlogan/hibana))**.
    - Reads directly from decode's neuron-major `w2_col` + `w2_col_scale` during prefill via cached 2D `CUtensorMap` TMA descriptors (using stable `ws.max_pairs` for `map_h`) and transposing `ldmatrix` + `__byte_perm` nibble unpack, while routing `w2_col_s2`'s rare `span > 3` fallback straight to `w2_col_scale` (`0.0f` bit-exact verified in `test_moe_prefill_w2col`). Streams `w2` chunks through a 24 MiB GPU staging buffer at load time and eliminates the duplicate row-major `w2` allocation completely.
    - **Reclaims `-10.87 GiB/rank` (`-21.74 GiB` total VRAM)** (`38.83 → 27.96 GiB` weights/rank, maxing out **`65,536` KV pages** + **`2,297–2,334` GDP checkpoints** with **`26–32 GiB` free OS headroom** and faster `14.5 s` load) while simultaneously speeding up MoE prefill **`1.24×`** at `T=4096` (`108.7 → 87.7 ms` × 28 layers) and pushing live cold prefill past **`7,176 tok/s`** (`4.4K: 5,836`, `17.4K: 7,026`, `34.7K: 7,176`, `69.2K: 7,164`, `138.4K: 6,873`, `276.8K: 6,204 tok/s`, `needle=True` on all, exact `357`/`270` greedy step parity, `158/174 = 90.80%` quality gate, `28/28` GPU superkernel tests, `9/9` E2E).
26. **[`patches/0026-exact-b5-b7-batch-buckets.patch`](patches/0026-exact-b5-b7-batch-buckets.patch)** + **[`watchdog.sh`](watchdog.sh)**:
    - **100% bit-exact (`0-KL`, `0 B` boot VRAM) exact `B=5` and `B=7` CUDA-graph batch buckets (`CHONKENGINE_EXTRA_B_BUCKETS=2`, inspired by `prestonlogan/hibana@fdb7c34`)**, completing exact coverage across `B ∈ {1..8, 12, 16, 24, 32}`. In 3-round greedy + stochastic same-binary A/B, lifts **`B=5` `+6.8%` greedy (`279.2 → 298.3 tok/s`) / `+6.2%` stoch (`266.5 → 282.9`)** and **`B=7` `+3.8%` greedy (`348.4 → 361.5`) / `+1.5%` stoch (`337.6 → 342.6`)**.
    - Pairs `start.sh` / `stop.sh` / `status.sh` with a lightweight dual-Spark UMA `MemAvailable < 3 GiB` watchdog ([`watchdog.sh`](watchdog.sh), `MEMORY_FLOOR_GIB=3`, inspired by [`prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark`](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark)) that logs peak/lowest available memory on both Sparks and cleanly stops `chonkengine-serve` before UMA exhaustion can hard-freeze a node.
27. **[`patches/0027-q2-zero-logits-compact-rescore.patch`](patches/0027-q2-zero-logits-compact-rescore.patch)**:
    - **100.000% bit-exact (`0-KL`) zero-logits Q2 MMA LM-head + compact BF16 rescore (`CHONKENGINE_Q2_ZERO_LOGITS=1`, inspired by [`einfachllm/tortoise`](https://github.com/einfachllm/tortoise))**.
    - Eliminates writing and scanning the full `M × 131,072` FP32 `lm_head` logits tensor on unconstrained decode/verify steps (`!has_mask && M <= q2_max_t`, with `has_mask` added to `GraphKey` so JSON-schema/grammar-constrained steps cleanly fall back to full logits). Each of 96 Q2 MMA CTAs reduces its local top-16 directly into a 12 KiB/token L2 partial buffer, merges to top-128 candidates, rescores them in exact `BF16` directly into compact `[M, 128]` score/id arrays, and feeds `head_verify_topk_compact` directly into `ws.local_topk`.
    - In isolated same-binary A/B (`0` vs `1`), achieved **100% identical trajectories and step counts** (`415/278/522/381` stoch, `357/270` greedy, `acc_len` `1.922 == 1.922` / `2.447 == 2.447`) and `9/9` E2E while lifting `ab_bench` **`+3.4%` stoch (`161.5 → 167.0 tok/s`)**, **`+2.9%` `B=4` (`278.7 → 286.7`)**, and **`+0.64%–+0.74%` greedy (`189.6 → 191.0`)**.
28. **[`patches/0028-sparse-w2-relu2-threshold.patch`](patches/0028-sparse-w2-relu2-threshold.patch)**:
    - **Sparse `W2` tiny-magnitude ReLU² activation pruning (`CHONKENGINE_SPARSE_W2_THRESH=0.01`, inspired by [`einfachllm/tortoise`](https://github.com/einfachllm/tortoise))**.
    - Replaces exact-zero (`!= 0`) masking in `moe_up_decode_m1_kernel` and `moe_up_decode_grouped_kernel` with a zero-overhead FP16 bit-magnitude check (`(__half_as_ushort(hv) & 0x7FFFu) > act_thresh_bits`; defaults to `0.0f` in C++ so bit-exact GPU unit tests stay unchanged, set to `0.01` in `start.sh`).
    - In isolated same-binary A/B, `0.01` lifted `stoch_4` **`+3.8%` (`163.9 → 170.1 tok/s`)**, `B=4` **`+3.6%` (`281.3 → 291.5`)**, and `B=8` **`+3.3%` (`379.7 → 392.4`)**. Stacked with Patch `0027`, reached **`293.69 tok/s` `B=4` (`+5.4%`)** on `ab_bench`, **`9/9` E2E**, and passed the full **174-task `--effort max` quality gate at `159/174 (91.38%)` in `161.03s`** (vs `155/174` in `167.14s` baseline, **`+3.8%` wall-clock**, `100%` STEM/tools/JSON/long-ctx/vision).

</details>

<details>
<summary><b>54 Experiments Tested & Rejected (Do Not Repeat)</b></summary>

Every rejected experiment below was measured on the live dual-Spark stack and dropped for regressing throughput, acceptance rate, or the 174-task quality gate:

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
| MSE-clipped NVFP4 on **target** `lm_head` (`CHONKENGINE_NVFP4_LM_HEAD=1`) | Verify dropped `-0.83 ms`, but MTP acceptance crashed `89.6% → 64.6%` (`204.1 → 161.3 tok/s`, `-21%`) from logit drift across 248K vocab | **Rejected** (keep target `lm_head` exact MXFP8 / Q2→exact-BF16) |
| PDL first-chunk weight preload (`pre_w`) in `mxfp8_gemv` / `nvfp4_gemv` | Extra live registers crossed GB10's 64-reg SM occupancy cliff (`B=8` dropped `282.8 → 266.8 tok/s`, `B=4` `219.9 → 209.6`) | **Rejected** |
| Fused `moe.gate + moe.down_proj` BF16 GEMV (`T=2..4`, bit-exact) | Dead-even on live HTTP (`111.79` vs `111.76`, `219.18` vs `219.68`, `281.71` vs `281.79`) — confirms DRAM-bandwidth wall | **Rejected** (not worth extra code complexity) |
| `nvfp4_gemv` `RowsPerWarp=2` at `T=3,4` | `+0.23 ms` slower on `T=4` verify | **Rejected** (keep `RowsPerWarp=1`) |
| `CHONKENGINE_L2_HINTS=1` (CUDA 13.0) | Flat (`15.27` vs `15.32 ms`), known ptxas bugs before CUDA 13.4 | **Rejected** |
| Autoregressive MTP rollout depth `k = 4..7` (`fixed_d4`/`d5`/`d7` & `dyn_mbx_d4`/`d7`, with `Q6_MAX_T=4` or `8`) | Trunk verify is already ~11 ms on `chonkengine`, so `k=4` (`T=5`) adds `+3.3–3.7 ms/step` (+22%) for only `+0.15–0.21` accepted tokens (+5–8%), dropping `math_max_greedy` `178.5 → 151.9–158.2 tok/s` (`fixed_d4`: `113–115` stoch / `133–136` greedy, `fixed_d5`: `102`, `fixed_d7`: `89`) | **Rejected** (keep `k ∈ {1, 2, 3}` with windowed dynamic policy in Patch 0009) |
| Narrowing MTP draft shortlist `64K → 32K` (`CHONKENGINE_MTP_SHORTLIST=32768`) | Dropped `code_max` `133.0 → 118.2 tok/s` and `code_max_greedy` `146.2 → 133.3 tok/s` (-8.8% on code; Tekken code merges span `[32768..65535]`), pulling stoch avg `141.4 → 136.5` and greedy `160.9 → 153.9` | **Rejected** (keep `65536`) |
| 2-bit MTP draft `lm_head` without rescore (`CHONKENGINE_Q2_DRAFT_HEAD=1`) | Lowered `mtp-accept` `1.71 → 1.67` and dropped greedy `max` `163.0 → 157.4 tok/s` (`math_greedy`: `185.9 → 173.0`) | **Rejected** (keep MSE-clipped NVFP4 on 64K draft shortlist) |
| `aux_stream` overlap of `moe_prefill` with Chunked WY TF32 GDP/DSA on `Pass::Prefill` (`CHONKENGINE_OVERLAP_LARGE=1`) | Regressed prefill by `-3.2%` (`32K: 6,174 → 5,979`, `64K: 5,813 → 5,627 tok/s`) from GB10 L2 contention vs. clean sequential + early mixer RoCEv2 overlap | **Rejected** (keep `aux_stream` overlap to `T <= 16` decode/verify) |
| Raising `PREFILL_CHUNK` from `4096 → 8192` | Flat on `16K–64K` (`32K: 6,174 → 6,199 tok/s`, `+0.4%`) while costing extra workspace VRAM and slower cold 4K TTFT (`859 → 1,317 ms`) | **Rejected** (keep `4096`) |
| Swapping checkpoint from `OpenUncensored` → `AikoKiss/NemoChonk-Nano-95B-A7B-ASI` (same Patch 0010 + `7.0.0-1027` binary) | Scored **lower** on the 174-task quality gate (`155/174 = 89.08%` vs `160/174 = 91.95%`; Python Code dropped `19/30 → 14/30` from `[THINK]` over-deliberation) **and** ran slower on stochastic decode (`146.4` vs `161.8 tok/s`, `-9.5%`, `stoch_acc_len: 1.819 → 1.719`; `B=4: 250.1` vs `269.3`; `B=8: 341.0–348.7` vs `360.8–362.2`) | **Rejected** (keep `OpenUncensored`) |
| Adaptive Top-K MoE routing (`min_k=6`, `mass=0.95` & `0.90` in `moe_decode.cu`) | MTP acceptance drop (`1.819 → 1.763` at `0.95`, `→ 1.703` at `0.90`) outweighed `W1` savings on `aux_stream`, slowing stochastic decode (`161.8 → 155.8` at `0.95`, `→ 149.5 tok/s` at `0.90`) | **Rejected** (keep full top-8 routing) |
| `Q6` (`6.25 b/wt`) on MoE `gate`, `down_proj`, and `up_proj` (`CHONKENGINE_Q6_MOE_LATENT=1..4`) | `m2` (`gate+down+up`) improved same-session `B=1` speed (`155.8 → 160.3` stoch-3 `+2.9%`, `164.4 → 175.1` greedy `+6.5%`; `B=4` `-3.6%`), **but** regressed the 174-task `--effort max` quality gate by `-7` tasks (`160/174 → 153/174 = 87.93%`; Python Code `19/30 → 14/30`, Math `47/50 → 46/50`, STEM `30/30 → 29/30`) | **Rejected** (keep MoE `gate`/`down_proj`/`up_proj` in bit-exact LBF12) |
| CUDA 13.4 (`nvcc 13.4.92` + `libcublas 13.8.0.4`) + `CHONKENGINE_L2_HINTS=1` (`L2::evict_first`) | Passed `test_superkernels` & `test_block_verify` on GB10 with driver `580.196.07` and `L2_HINTS=1` recovered `cu134` vs `cu134_l2off` (`B=4: 241.0 → 245.8`, `B=8: 333.0 → 348.3`), **but** still ran slower than CUDA 13.0.88 across same-session back-to-back runs (`152.4` vs `155.7` stoch-3, `74.7` vs `76.4` greedy steps/s, `B=4: 245.8` vs `255.2`, `B=8: 348.3` vs `350.3`) | **Rejected** (stay on stock CUDA 13.0.88) |
| MTP DSA Indexer Bypass (`CHONKENGINE_MTP_SKIP_INDEXER=1`, sink-64 + local-1984 window on MTP) | Hidden inside `aux_stream` MoE overlap on short context (`155.8` vs `155.3` stoch-3 `+0.3%`, `164.5` vs `164.2` greedy `+0.2%`) while dipping `B=8` (`355.4 → 348.5` `-1.9%` in `ab_myllmbox`, `353.0 → 348.0` `-1.4%` in `ab_bench`) | **Rejected** (keep full MTP indexer) |
| Pre-trained 3-Tap EAGLE-3 + HASS drafters from `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap` (`eagle3_v7_stock` & `eagle3_v7_blackfrost` overlaid onto `OpenUncensored`) | Boosted non-thinking JSON (`json_max: 150.3 → 158.9` `+5.7%`, `effort=low` JSON `187.4 → 191.4`), **but** regressed default `reasoning_effort="max"` (`[THINK]`) acceptance (`1.819 → 1.721 / 1.750` stoch, `2.154 → 2.062 / 2.122` greedy) and speed (`155.6 → 148.2 / 143.0` stoch-3, `164.2 → 158.3 / 159.8` greedy) because pre-trained drafters used 0% `effort="max"` traces (70% `low` / 30% `none`) and different checkpoints | **Rejected** (keep native MTP drafter unless trained on-policy on `OpenUncensored` with `effort="max"` traces) |
| Swapping checkpoint from `OpenUncensored` → `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` (SHA-256 verified, same Patch 0012 binary) | Won `B=1` greedy (`166.5 → 173.5 tok/s`, `+4.2%`), **but** tied on 12-prompt `B=1` stochastic (`142.87` vs `142.45 tok/s`, `acc 1.781` vs `1.766`), lagged on `ab_myllmbox`/`ab_bench` stoch (`144.9/146.3` vs `152.7/156.8`) & `B=4` (`244.7` vs `251.0`), and **regressed** the 174-task `--effort max` quality gate (`154/174 = 88.51%` vs `156–159/174`; `stem_logic` dropped `30/30 → 27/30` due to 3 tasks hitting the 512-token `[THINK]` cap) | **Rejected** (keep `OpenUncensored`) |
| Custom on-policy `effort="max"` 3-Tap EAGLE-3 + HASS (`K=3`) drafter trained directly on `OpenUncensored` (Round 1: `2,200×768` synthetic templates; Round 2: `2,200×768` 100%-wild HF prompts `Magicoder`/`MetaMathQA`/`UltraChat`/`SQL`/`oasst2`, `KL=0.95/CE=0.05`) | Round 1 overfit templates (`+23.5%` val `2.347 → 2.898`, `208 tok/s` on held-out templates, but `-4%` unseen). Round 2 genuinely lifted held-out wild val `+7.0%` (`2.401 → 2.568`) and 24-prompt unseen stochastic acc `+2.0%` (`1.769 → 1.804`), **but** the `+0.26 ms/step` runtime overhead of `fc_3tap` (`[3072×9216]`) + 3-tap RMSNorm captures cancelled the gain (`142.03` vs `142.21 tok/s` stoch, `154.63` vs `157.58` greedy) — while diagnosing it led directly to zero-cost Patch `0013`! | **Rejected** (keep stock pretrained `mtp_layers.0` + Patch `0013` draft temp calibration) |
| `DenseW2ColFp8` sparse `W2` on 4 Dense MLPs / 28 Shared Experts (`spark.cu` v9) | On our stack, Dense MLPs already use `Q6` (`rel_l2 = 0.0216` vs MXFP8 `0.0273`), and `DenseW2ColFp8` was `2.2×` slower than `Q6` at `M=4` (`95.8` vs `43.2 us`), dropping live step rate `-3.9%` (`157.3 → 152.3` stoch, `166.9 → 160.2` greedy); Shared Experts `w2` dropped stoch to `150.8 tok/s` | **Rejected** (keep Dense MLPs in `Q6`) |
| Spectral Conformal `W1` Early-Exit (`spark.cu` v9, `SPW1H001`, `c=4.5` & `c=3.5`) | Verified `0.0f` bit-exact at `c=100` (`69.5%` survivors at `c=4.5`), **but** on TP=2 (`inter_dim=2048` + `MXFP4-S2` + `aux_stream` overlap), 3-kernel launch overhead + `16 MB/layer` `p16` reads cut step rate `-8.7%` at `c=4.5` (`157.3 → 148.7` stoch) and `-7.9%` at `c=3.5` (`148.0`) | **Rejected** (keep `MXFP4-S2` `W1` on `aux_stream`) |
| `WHT16-NVFP4` + 19-step MSE + Frobenius norm compensation (`spark.cu` v9, both unfused `prep_x` and fused in-register FP16×2 `wht16_h2x8`) | Boosted greedy acceptance `+10%` (`2.21 → 2.43–2.45`, `173.8–175.5 tok/s`), **but** on top of our already 7-step MSE-clipped per-row NVFP4, Frobenius norm inflation slightly raised `rel_l2` (`0.0874 → 0.0886`) and **regressed** the 174-task `--effort max` quality gate (`152/174 = 87.36%` alone, `154/174` with `KL_ARB=1`, vs `158–160/174` baseline; `python_code` `12/30` due to verbosity) | **Rejected** (zero quality loss policy) |
| W4A4 (`m16n8k64`) MoE prefill (`spark.cu` v9) | Quantizing prefill activations from 8-bit `E4M3` to 4-bit `E2M1` risks quality while bit-exact `K=128` W4A8 (`Patch 0019`) already saturates `90–93%` of GB10 peak LPDDR5X bandwidth (`6.4–6.7K tok/s` @ 16K–64K) | **Rejected** (keep exact W4A8 `K=128` prefill + Patch 0016 warm-suffix `T <= 32`) |
| Draft-only `top_p = 0.85` (`CHONKENGINE_MTP_DRAFT_TOP_P=0.85`) alongside `scale=1.50` | Flat on 36-prompt unseen stochastic (`143.69` vs `143.57 tok/s`, `acc 1.816` vs `1.815`), whereas `CHONKENGINE_MTP_DRAFT_MIN_P=0.05` cleanly lifted `143.57 → 144.24 tok/s` (`+0.47%`) | **Rejected** (keep `CHONKENGINE_MTP_DRAFT_MIN_P=0.05` in Patch 0018) |
| `ld.global.nc.v4.b64` (32B vector loads) in `moe_up_decode` (`CHONKENGINE_MOE_W1_V4B64=1`, `sojufx` `moe4.cu`) | Bit-exact (`0.0f`), **but** regressed solo (`156.98 → 155.84` stoch, `181.01 → 179.25` greedy, `B=4: 258.7 → 253.3`) and slowed `BATCH=6` by `-0.7 tok/s` on GB10 | **Rejected** (keep 16B `uint4` loads on `W1`) |
| Single-kernel fused sparse `W1 + W2` MoE decode (`CHONKENGINE_MOE_FUSED_SPARSE=1`, `sojufx` `moe4.cu`) | Eliminated `act` intermediate traffic, **but** FP16 accumulator 1-ULP shift dropped `greedy_acc_len` (`2.447 → 2.098`, `181.0 → 170.6 tok/s`, `-5.8%`) and trailed unfused `BATCH=6` at `M=4` | **Rejected** (keep bit-exact unfused `W1` + `BATCH=6` sparse `W2`) |
| High-priority `aux_stream_` (`CHONKENGINE_AUX_STREAM_PRIO=1`, `sojufx` style) | Starved main-stream GDP/DSA + RoCEv2 collectives (`157.0 → 155.9` stoch, `B=4: 258.7 → 253.2`, `B=8: 364.9 → 359.2`); inverting it to prioritize `stream_` (`MAIN_STREAM_PRIO=1`) won `+6.9..+7.7 tok/s` on `B=4..8`! | **Rejected** (ship `CHONKENGINE_MAIN_STREAM_PRIO=1` in Patch 0020) |
| Fusing `gdp_gating` into 1-warp `gdp_decode` / `gdp_record` CTA (`CHONKENGINE_GDP_FUSE_GATES=1`, `sojufx` `gdp_fused_decode`) | Bit-exact (`0.0f`), **but** extra register/expf pressure inside the 1-warp recurrence CTA slowed live decode `-0.6%` to `-2.0%` vs PDL-hidden separate `gdp_gating` (`157.0 → 156.1`, `B=4: 258.7 → 253.6`) | **Rejected** (keep PDL-overlapped `gdp_gating`) |
| `CHONKENGINE_SPARSE_W2_BATCH=8` (8-wide sparse `W2` column load batching) | Crossed GB10 register-spill threshold vs `BATCH=6`, dropping `B=1` stoch `164.0 → 160.0` (`-2.4%`), `B=4` `286.7 → 273.2` (`-4.7%`), and `B=8` `388.7 → 368.2` (`-5.3%`) | **Rejected** (keep `BATCH=6` in Patch 0020) |
| `CHONKENGINE_Q2_LM_HEAD_MAX_T=32` (4 MMA screen passes at `T=17..32`) | 4× `Q2 MMA` passes (`~2.6 ms`) slower than native MXFP8 Tensor Core GEMM (`~1.7 ms`), slightly dipping `B=4` (`286.7 → 280.3`) and `B=8` (`388.7 → 385.1`) vs `MAX_T=16` | **Rejected** (keep `MAX_T=16` in Patch 0020) |
| `CHONKENGINE_MTP_DRAFT_TEMP_SCALE=1.25` (`0.80×` draft temp, `MiaAI-Lab` #10) vs `1.50` (`0.667×`) | Regressed `stoch_3_avg` `165.32 → 162.88` (`-1.5%`), `stoch_4_avg` `168.88 → 162.85` (`-3.6%`), and `stoch_acc_len` `1.958 → 1.855` (`-5.3%`) alongside `draft min_p=0.05` | **Rejected** (keep `1.50` from Patch 0013) |
| `CHONKENGINE_AUTO_BATCH_CAP=2` (`B=4..16` `k=2`) & `CHONKENGINE_AUTO_NOMTP_MIN_B=33` (`B=24..32` `k=1`) | `cap=2` regressed `B=4` (`280.3 → 258.4`, `-7.8%`), `B=8` (`380.3 → 349.5`, `-8.1%`), `B=16` (`504.3 → 413.2`, `-18.1%`); `nomtp=33` regressed `B=24` (`526.9 → 484.5`, `-8.0%`) and `B=32` (`689.4 → 606.0`, `-12.1%`) by exceeding `kMoeDecodeMaxTokens=32` | **Rejected** (keep `cap=1` and promote `nomtp=17` in Patch 0021) |
| `cp.async.cg.shared.global.L2::256B` fetch-size hints (`mxfp8_kernels.cu`, `moe_prefill.cu`, `gdp.cu`, `memory.cuh`; `MiaAI-Lab` style) | Passed 26/26 GPU superkernel tests, but flat on `16K–64K` prefill (`6650 / 6712 / 6446` vs `6669 / 6703 / 6446`) and slightly slower on `4K` prefill (`5630` vs `5789`, `-2.8%`), bit-exact greedy (`188.9` vs `190.1`, `-0.7%`), and `B=32` (`683.4` vs `689.4`, `-0.9%`) | **Rejected** (keep plain `cp.async.cg`) |
| `BQ=4` dense causal Flash-MQA prefill (`Shared<4>` = `40 KiB`, `__launch_bounds__(128, 2)` in `dsa_attention.cu`; `MiaAI-Lab` `NC_DSA_DENSE_BQ4` style) | Passed all FP64 oracle tests, `+0.2%` on pure dense `2K` (`4928` vs `4918`, `-1.3 ms`), **but** regressed `4K–64K` prefill `-0.3%` to `-0.8%` (`4K: 5682 → 5635`, `16K: 6653 → 6618`, `32K: 6706 → 6687`, `64K: 6456 → 6431`) because `40 KiB` SMEM reduced sparse-row occupancy (`3 → 2` CTAs/SM) | **Rejected** (keep `32 KiB` `3 CTAs/SM` `dsa_attention_prefill_kernel`) |
| `INT4-asym-g32` (`u4.4` fractional zero-point, `4.50 b/wt`, zero extra VRAM; inspired by `tonyd2wild` E32) on MTP draft (`int4_mtp`) and all 4-bit layers (`int4_all`) | Cut weight quantization `rel_l2` by `-14.5%` to `-17.5%` (`0.0743` vs `0.0868` NVFP4) and ran `3.8–7.2%` faster in microbench (`420.6` vs `453.3 us` @ `T=1` on `[32768×3072]`), **but** in isolated same-binary live A/B, uniform g32 spacing hurt greedy code MTP acceptance (`2.148 → 1.903` `int4_mtp` / `1.962` `int4_all`), dropping `greedy_avg` `189.13 → 181.89` (`-3.8%`) / `183.40` (`-3.0%`) and `stoch_3_avg` `170.23 → 168.15` / `169.15` vs block-16 `E2M1` NVFP4 | **Rejected** (keep block-16 MSE-clipped NVFP4) |
| Cache-only MTP KV refresh on SAM copy rounds (`CHONKENGINE_SAM_SKIP_MTP=1` always & `=2` streak-only, skipping terminal MTP attn/MoE/head via `run_mtp_step(..., cache_only=true)`; inspired by `prestonlogan/hibana@e53b813498`) | Gained `+1.0–1.2%` on pure long JSON copy (`363.4 → 367.7 / 367.0 tok/s` on identical 72 steps, ~0.35 ms/step saved), **flat** on `bench_extra.py edit` (`326.3` vs `327.3` / `323.9 tok/s`, 8/8 correct), and **regressed** multi-turn coding agent `bench_agent.py` (`177.6 → 176.4` `-0.7%` / `173.5` `-2.3%`) because losing the exit-round MTP draft on short copy bursts costs `~4–5 ms` vs `0.35 ms` saved per copy round | **Rejected** (keep `depth=1` MTP refresh from Patch 0012) |
| Static long-context MTP depth cap (`CHONKENGINE_MTP_LONG_CTX=8192`, `MTP_LONG_MAX_K ∈ {2, 1, 0}`; inspired by `prestonlogan/hibana@7588b35420`) | On ChonkEngine, both trunk and `mtp_layers.0` use constant-cost top-2048 sparse DSA + Patch `0022` `u8`-rank indexer (`16.0 ms/step` @ 27.7K → `18.2 ms/step` @ 221.2K) and Patch `0009` `mbx` already adapts `k ∈ {1,2,3}` dynamically. Capping `k <= 2` regressed `27.7K` (`145.6/143.9 → 141.6/133.7`, `-2.7%/-7.1%`) and `221.2K` greedy (`129.7 → 108.1`, `-16.6%`); `k <= 1` (`113.3/103.3` @ 221K) and `k = 0` (`87.1/87.5` @ 221K) were slower across all lengths | **Rejected** (keep dynamic `mbx` policy uncapped across `1M` context) |
| Partial-K stage-1 scan on MTP draft `lm_head` (`D=1536/3072` + top-512 rescore; inspired by `prestonlogan/hibana@df864acfb0`) | Microbench in `test_superkernels` measured our 64K NVFP4 draft shortlist (`[32768×3072]/rank`) at just **`183.5 us`** (`0.183 ms`/draft). Halving `K` (`~92 us`) + top-k/rescore (`~40–60 us`) leaves `<40 us/draft` (`<0.8%` theoretical ceiling) while risking acceptance dip (`-0.11pp`) | **Rejected** (keep full-K 64K NVFP4 draft shortlist from Patch 0005) |
| LPT descending-count MoE prefill tile bucket-sort (`CHONKENGINE_MOE_PREFILL_LPT=1`; inspired by `spark.cu` `v12.0.0`) | Passed `27/27` GPU tests (`0.0f` bit-exact), **but** regressed live `4K–128K` cold prefill `-3.5%` to `-4.2%` (`5535 / 6568 / 6704 / 6680 / 6377` vs ctrl `5737 / 6801 / 6935 / 6903 / 6657 tok/s`) because scrambling expert ID order destroys GB10 L2 weight reuse across consecutive tiles of the same expert | **Rejected** (keep expert-contiguous tile ordering in `moe_prefill.cu`) |
| L2-resident Shared-MLP prefill tiling (`CHONKENGINE_PF_SH_TILE=2048` & `1024`; inspired by `spark.cu` `v12.0.0`) | Bit-exact, **but** regressed live `4K–128K` cold prefill `-0.7%` to `-2.3%` (`2048`: `5613 / 6732 / 6887 / 6850 / 6517`; `1024`: `5607 / 6694 / 6863 / 6820 / 6503` vs ctrl `5737 / 6801 / 6935 / 6903 / 6657`) because extra `shared_w1`/`shared_w2` weight re-reads outweighed L2 `ffn_h` savings | **Rejected** (keep full-chunk `T=4096` shared MLP prefill) |
| `G=2` union-query Sparse-MQA prefill (`CHONKENGINE_DSA_SPARSE_UNION=1`, streaming 2-pointer merge; inspired by `spark.cu` `v12.0.0`) | Verified exact (`rel_l2 = 3.6e-5`), **but** regressed microbench (`2.21 → 3.38 ms`, `0.65×`) and live `4K–128K` cold prefill `-3.5%` to `-7.6%` (`5539 / 6408 / 6485 / 6425 / 6148` vs ctrl `5737 / 6801 / 6935 / 6903 / 6657`) because `attend<1>` already saturates all 16 MMA rows on `K` | **Rejected** (keep `attend<1>` sparse prefill in `dsa_attention.cu`) |
| Per-step EVICT `top1_prob` draft pruning on native MTP (`CHONKENGINE_MTP_EVICT=1`, `ratio ∈ {0.06, 0.08, 0.12}`; inspired by `spark.cu` `v12.0.0`) | Regressed greedy `-4.8%` at `r=0.12` (`188.5 → 179.6 tok/s`); stoch-only (`r=0.08`, `min_k=1`) was noise across two 16-prompt (`8,192`-tok) unseen seeds (`seed-1: 152.30 → 154.10`, `seed-2: 156.17 → 152.12`) because Patch `0009` (`mbx`) + Patch `0013` (`scale=1.50`) already calibrate `k ∈ {1,2,3}` tightly | **Rejected** (keep Patch 0009 + Patch 0013 without per-step EVICT pruning) |
| Extending SIMT `Q6` GEMV from `T <= 4` to `T <= 8` (`CHONKENGINE_Q6_MAX_T=8`; inspired by `prestonlogan/hibana@75f050c`) | Unlike `b12x`, `chonkengine`'s native small-M MXFP8 Tensor Core kernel already hits `426.8 us` at `T=8` (`[32768×3072]`) vs SIMT `Q6`'s `458.5 us` (`0.931×`). Live A/B was flat on `SAM copy`/`json` (`383.0` vs `383.5`, `361.7` vs `362.5`) and `B=2..4` (`±1%`), while perturbing `code_max_greedy` (`357 → 376` steps, `168.6 → 161.1 tok/s`) | **Rejected** (keep `CHONKENGINE_Q6_MAX_T=4`) |
| `Q6` (`INT6` half-warp small-K kernel) on `routed_expert_up_proj` alone (`CHONKENGINE_Q6_UP_PROJ=1`, keeping `gate` & `down_proj` in exact `LBF12`; inspired by `prestonlogan/hibana@6213851`) | Regressed `greedy_avg` (`189.0 → 185.8 tok/s`, `acc_len: 2.447 → 2.397`), `stoch_acc_len` (`1.864 → 1.823`), and `SAM json` (`362.5 → 314.4`, `-13.3%`), and caused `OAK` warm-up over-thinking on `OpenUncensored` (whose abliteration edited `up_proj`) | **Rejected** (keep `gate`/`down_proj`/`up_proj` in bit-exact `LBF12`) |
| Aggressive Sparse `W2` ReLU² thresholds (`0.02`, `0.05`) & surgical `tanh.approx.f32` (`CHONKENGINE_FAST_TANH_RELU2=1`; inspired by `einfachllm/tortoise`) | `0.02` & `0.05` lowered stochastic acceptance (`1.922 → 1.852 / 1.840`), pushed `code_max_greedy` `357 → 408` steps (`0.02`), and caused warm-up drift (`0.05`). `tanh.approx.f32` regressed greedy (`188.8 → 185.9`, `-1.5%`, `code` `357 → 380` steps) | **Rejected** (promote only `0.01` with exact `tanhf` in Patch `0028`) |
| Ungated FP8 Tensor Core DSA Sparse MQA (`CHONKENGINE_DSA_FP8_TC=1`, 20 KiB `SharedFp8` 4 CTAs/SM + 48-split decode + packed prefill; inspired by `einfachllm/tortoise`) | Passed 28/28 GPU tests (14/14 FP64 DSA) & `9/9` E2E; gained `+0.6–1.0%` cold prefill (`16K–128K`) and `-2.0% to -4.5% ms/step` on `16K–110K` decode, **but** 48-split + reduce launch overhead slightly slowed short-context `B=4/8` (`-0.6%` to `-1.7%`) and FP16-TC rounding shifted short greedy trajectories | **Deferred** (revisit only if gated to prefill & `kv_len >= 1024`) |
| Opt-in `kind::mxf4` (`m16n8k64`, `scale_vec::2X`) W4A4 MoE prefill directly on `w2_col` (`CHONKENGINE_MOE_PREFILL_W4A4=1`; adapted from `einfachllm/tortoise`) | Passed `9/9` E2E & all `4K–221K` needles, **but** only gained `+1.2–2.1%` cold prefill (`7198 → 7285` @ 32K, `7163 → 7266` @ 64K, `6896 → 6982` @ 128K) because Patch `0025` TMA W4A8 (`87.2 ms` @ `T=4096`) is already `~95%` LPDDR5X weight-BW bound (`82.4 ms` floor), making 4-bit activation error (`rel_l2 = 0.165`) a bad trade | **Rejected** (keep bit-exact TMA W4A8 `w2_col` prefill in Patch `0025`) |

</details>

---

## License & Credits

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md)).

Built with gratitude on top of the open-source DGX Spark & Blackwell ecosystem:
- **[`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks)** — native Blackwell `sm_121a` TP=2 RoCEv2 inference engine
- **[`andginja/spark.cu`](https://github.com/andginja/spark.cu)** — bit-exact `MXFP4-S2` scale packing, KL-arbitrage Q6 protection, and `O(1)` Online Suffix Automaton (MIT)
- **[`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)** — selective 4-bit MSE-clipping & GSM8K-50 evaluation insights
- **[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)** — lossless shortlist & bit-exact packed BF16 ideas
- **[`myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe`](https://github.com/myllmbox/NemoChonk-Nano-95B-A7B-cluster-recipe)** — windowed dynamic draft-depth policy & DGX Spark UMA host hygiene
- **[`sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark)** & **[`dilolabs/nosia-nano`](https://github.com/dilolabs/nosia-nano)** — Tensor Core `m16n8k16` coarse-to-fine `lm_head` screening & batched sparse MoE column load techniques
- **[`prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark`](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark)** & **[`prestonlogan/hibana`](https://github.com/prestonlogan/hibana)** — SAM image-placeholder guard, single-copy `w2_col` TMA MoE prefill adaptation, exact `B=5, 7` graph buckets, and UMA `MemAvailable` watchdog (MIT)
- **[`einfachllm/tortoise`](https://github.com/einfachllm/tortoise)** — zero-logits Q2 `lm_head` screening & sparse `W2` ReLU² activation pruning inspiration
- **Mistral AI** for Mistral 5 Nano and **OpenUncensored** for the abliterated checkpoint
