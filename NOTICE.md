# Third-Party Notices & Attribution

This repository packages scripts, host-tuning recipes, benchmark harnesses, and surgical patches for running **NemoChonk-Nano-95B-A7B** on dual NVIDIA DGX Sparks.

- **Inference Engine:** [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (pinned to Wave 3 / Blood rewrite commit `c15083a`), licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)). All core Blackwell `sm_121a` MXFP8/MXFP6/Q5/MXFP4/V6 MoE/Stream-K/Tree-GDP/DSA kernels, embedded Blood PTX cubins, Pixtral 30L vision encoder, dynamic speculative tree + MTP drafting, and dual-rail RoCEv2 TP=2 RDMA transport come from upstream `chonkengine-dual-sparks`.
- **Blood Runtime / Compiler:** [`anomalyco/blood`](https://github.com/anomalyco/blood) (`v0.0.24`), used for the optional direct-WQE `mlx5dv` RDMA proxy and host acceleration libraries.
- **Base Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) by Mistral AI.
- **Abliterated Checkpoint:** [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) by OpenUncensored.
- **Pure-MTP v3 Speculative Overlay & 32K FR-Spec Shortlist:** [`svpg-labs/mistral5-nano-mtp-overlay`](https://huggingface.co/svpg-labs/mistral5-nano-mtp-overlay) (`2026 - Mistral`, distributed under the Mistral 5 Ecosystem Open-Weight License).
- **Historical Recipe Inspiration (`e51828e9` 28-patch era, preserved in git history at `c18141d`):** [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark), [`andginja/spark.cu`](https://github.com/andginja/spark.cu) (MIT), [`sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark), [`prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark`](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark) & [`prestonlogan/hibana`](https://github.com/prestonlogan/hibana) (MIT), and [`einfachllm/tortoise`](https://github.com/einfachllm/tortoise).

Our additions in `patches/` and operational scripts are released under the Apache License 2.0.
