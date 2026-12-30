# Third-Party Notices & Attribution

This repository packages scripts, host-tuning recipes, benchmark harnesses, and surgical patches for running **NemoChonk-Nano-95B-A7B** on dual NVIDIA DGX Sparks.

- **Inference Engine:** [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (pinned to commit `e51828e9`), licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)). All core Blackwell `sm_121a` MXFP8/MXFP4 kernels, GDP, DSA sparse attention, Pixtral 30L vision encoder, MTP drafting, and dual-rail RoCEv2 TP=2 RDMA transport come from upstream `chonkengine-dual-sparks`.
- **Base Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI.
- **Abliterated Checkpoint:** [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) by OpenUncensored.
- **Selective 4-bit MSE-Clipping & GSM8K-50 Inspiration:** [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark).
- **MXFP4-S2 Packing, KL-Arbitrage, Online Suffix Automaton (`suffix_automaton.h`), `u8`-Rank L2 DSA Indexer, & TMA `w2_col` MoE Prefill (`ldmatrix_trans`):** [`andginja/spark.cu`](https://github.com/andginja/spark.cu), licensed under the MIT License.
- **Tensor Core `m16n8k16` Q2 `lm_head` Screen & Batched Sparse `W2` Load Inspiration:** [`sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark).
- **SAM Image-Placeholder Guard, Single-Copy `w2_col` TMA Prefill Adaptation, `B=5, 7` Graph Buckets, & UMA `MemAvailable` Watchdog:** [`prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark`](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark) & [`prestonlogan/hibana`](https://github.com/prestonlogan/hibana), licensed under the MIT License.
- **Zero-Logits Q2 `lm_head` Screening & Sparse `W2` ReLU² Activation Threshold Inspiration:** [`einfachllm/tortoise`](https://github.com/einfachllm/tortoise).

Our additions in `patches/` (NVFP4 draft-only `lm_head` and OpenAI/Moss `reasoning_effort` alias mapping) and operational scripts are released under the Apache License 2.0.
