<div align="center">

# sSAM: Constant-VRAM Long-Context Inference, Exact Symbolic Recall & Zero-Draft-Model-VRAM Speculative Decoding
### sSAM：恒定显存超长上下文推理、精确符号召回与零草稿模型显存投机解码

**A Neuro-Symbolic Heterogeneous Inference Framework — Running 72B Dense Models to 2M Context & 12.72x Zero-Draft-Model Speculative Speedup on a Single NVIDIA A100 80GB**  
**面向上下文显存受限场景的神经-符号异构推理加速与显存压缩架构 — 单卡 A100 80GB 驱动 72B 稠密模型稳跑 2M 上下文并实现 12.72 倍零草稿模型显存投机加速**

[![Official RULER v0.4.2](https://img.shields.io/badge/Official%20RULER%2013--Task%20v0.4.2-88.41%25%20%40%2041.28x%20KV-DC2626?style=flat-square)](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.pdf)
[![A100 72B Dense](https://img.shields.io/badge/1x%20A100%2080GB%2072B%20Dense-2M%20Context%20(3%2C934.6x%20KV)-0B5FFF?style=flat-square)](#spotlight-single-nvidia-a100-80gb--72b-dense-model)
[![Speculative Speedup](https://img.shields.io/badge/Zero--Draft--Model%20Speculative-12.72x%20Bit--Exact-16A34A?style=flat-square)](#3-zero-draft-model-vram-speculative-decoding-k-sweep)
[![A100 30B MoE](https://img.shields.io/badge/1x%20A100%2080GB%2030B--A3B%20MoE-4M%20Context%20(4%2C013.6x%20KV)-6D28D9?style=flat-square)](#cross-tier-hardware-scaling)
[![Black-Box Audit](https://img.shields.io/badge/Offline%20Black--Box%20Audit-5%2F5%20Gates%20PASS-0F766E?style=flat-square)](docs/BLACKBOX_VERIFICATION.md)
[![External API](https://img.shields.io/badge/External%20API-Opening%20Soon%20for%20Testing-2563EB?style=flat-square)](docs/BLACKBOX_VERIFICATION.md)
[![Technical Report PDF](https://img.shields.io/badge/Technical%20Report%20v0.2.1-English%20PDF-374151?style=flat-square)](reports/sSAM_Technical_Report_External_v0.2.1_EN.pdf)
[![Contact](https://img.shields.io/badge/Research%20Contact-mtj5576%40gmail.com-EA580C?style=flat-square)](mailto:mtj5576@gmail.com)

[Official RULER v0.4.2 Spotlight](#official-nvidiaruler-13-task-benchmark-spotlight-ssam-v042) •
[RULER Report EN (PDF)](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.pdf) •
[Technical Report EN (PDF)](reports/sSAM_Technical_Report_External_v0.2.1_EN.pdf) •
[External API (Opening Soon)](docs/BLACKBOX_VERIFICATION.md) •
[Harness Scripts](harness/) •
[Raw JSON Logs](results/raw/) •
[A100 72B Dense Spotlight](#spotlight-single-nvidia-a100-80gb--72b-dense-model) •
[Cross-Tier Benchmarks](docs/BENCHMARK_RESULTS.md) •
[Architecture](#architecture-at-a-glance) •
[Honest Boundaries](#honest-boundaries--known-limitations) •
[Verification & Audit](docs/BLACKBOX_VERIFICATION.md) •
[Contact & Collaboration](#open-research-directions--collaboration)

</div>

---

> **External API Testing Notice / 外部 API 测试开放公告**  
> **An external OpenAI-compatible API endpoint for sSAM v0.4.2+ will open soon for independent testing (近期将开放外部 API 测试接口，支持 OpenAI 兼容协议，供外部研究者与工程团队直接在线实测 sSAM 长上下文推理表现).**  
> This repository publishes our external English technical reports ([v0.4.2 Official RULER Report PDF](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.pdf) • [v0.2.1 Cross-Hardware Report PDF](reports/sSAM_Technical_Report_External_v0.2.1_EN.pdf)), sanitized raw JSON benchmark logs ([`results/raw/`](results/raw/) + [`results/manifest.json`](results/manifest.json) + [`scripts/verify_benchmark_tables.py`](scripts/verify_benchmark_tables.py)), and open-source evaluation harness scripts ([`harness/`](harness/)). Public v0.2.1 binary downloads have been retired, and proprietary core engine source code is not open-sourced here. Reach out at **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)** or open an [evaluation access issue](.github/ISSUE_TEMPLATE/blackbox_eval_request.yml) to reserve early API testing access.

---

## Overview

Modern long-context LLM serving faces a fundamental memory-bandwidth wall: standard KV caches scale linearly with sequence length and batch size, forcing early CUDA OOM on single GPUs while turning autoregressive decoding into a memory-bound bottleneck. Existing eviction methods (such as sliding-window or streaming caches) bound VRAM, but permanently destroy exact literal recall once tokens leave the physical window.

**sSAM** addresses both challenges simultaneously without training, fine-tuning, auxiliary draft models, or custom CUDA kernels:

- **Physical $O(1)$ Constant-VRAM KV Cache**: In-place ring-buffer physical eviction bounds GPU KV memory to a fixed window and maintains strictly linear $O(L)$ chunked prefill throughput from 2K to **2M–4M tokens**.
- **Mathematically Bounded Exact Symbolic Recall**: A linear-time $O(n)$ online symbolic index maintained on host CPU (accelerated via Rust) compensates evicted literal memory with **0 MiB extra GPU VRAM**, applying bounded probability-space compensation with a provable per-step cross-entropy upper bound.
- **Zero-Draft-Model-VRAM Speculative Decoding**: The same CPU symbolic index proposes multi-token drafts ($K \in \{4, 8, 16\}$) verified in a single GPU forward pass (using only a small temporary KV verification slack of $+0.0$–$5.0\text{ MiB}$, with $0\text{ MiB}$ draft model weights), amortizing weight-loading bandwidth for up to **12.72x bit-exact speedup** on dense 72B models.
- **Chunked Continuous Batching**: Combines bounded physical KV slots with multi-tenant CPU symbolic tracking to eliminate concurrency OOM walls while outperforming native full-KV throughput and maintaining **100% concurrent exact UUID recall**.

### Headline Real-Hardware Benchmark Summary

| Hardware Tier | Target Model | Native OOM Wall | sSAM Verified Context | Physical KV Compression | Peak Speculative Speedup (vs Fair Ring AR) | Continuous Batching Highlight |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1x A100 80GB** | **Qwen2.5-72B-Instruct (GPTQ-Int8, Dense)** | **32K OOM** | **2M (2,097,152)** | **3,934.6x** (166.6 MiB vs 640 GiB) | **12.72x** (`47.31 tok/s`, 100% bit-exact) | **B=8 breaks OOM** (`5.19 tok/s`, 15/15 UUID 100%) |
| **1x A100 80GB** | **Qwen3-30B-A3B-Instruct (BF16, MoE)** | **256K OOM** | **4M (4,194,304)** | **4,013.6x** (98.0 MiB vs 384 GiB) | **9.33x** (`58.89 tok/s`, 100% bit-exact) | **B=32 breaks OOM** (`20.46 tok/s`, 8x KV saved) |
| **1x L4 24GB** | **Qwen3-32B (4-bit NF4)** | **16K OOM** | **128K (131,072)** | **253.5x** (129.3 MiB vs 32 GiB) | **6.86x** (`47.74 tok/s`, 100% bit-exact) | 8K UUID + 3x overwrite 2/2 exact (93.6% evicted) |
| **1x L4 24GB** | **Qwen2.5-14B-Instruct-1M (4-bit, Black-Box)** | **64K OOM** | **256K (262,144)** | **1,004.4x** (48.9 MiB vs 48 GiB) | **8.53x fast / 8.33x strict** (100% exact, +0 MB) | **B=8 saves 7.59 GiB** (`8.04 vs 7.70 tok/s`, 15/15 100%) |
| **1x L4 24GB** | **Qwen2.5-7B (BF16)** | — | **16K** | **62.8x** (14.3 MiB vs 896 MiB) | **3.10x** lossless stochastic (beats HF PLD +12.9%) | WikiText-2 16K PPL delta **+1.38%** (`5.40 -> 5.47`) |
| **1x RTX 3060 6GB** | **Qwen2.5-7B (4-bit) / 0.5B (BF16)** | **12K thrash** (`0.21 tok/s`) | **32K** (`13.9 tok/s`) | **62.33x** decode survival at 12K | — | 0.5B **B=64** breaks OOM (`107.1 tok/s`, 64/64 100%) |

---

## Official NVIDIA/RULER 13-Task Benchmark Spotlight (sSAM v0.4.2)

We evaluated **sSAM v0.4.2** on the official **NVIDIA/RULER 13-task suite** (COLM 2024, pinned commit `db43f92`, covering 8 NIAH retrieval tasks, multi-hop variable tracing `vt`, global aggregation `cwe`/`fwe`, and multi-document QA `qa_1`/`qa_2`; `N=10` samples/task = 130 evaluations per length/method, 2,080 runs total) using **`Qwen/Qwen2.5-7B-Instruct` (BF16)** on a single **NVIDIA L4 (22.0 GiB)** under native RoPE and a **strict equal physical KV budget (`B=388` slots)** across all 7 compressed architectures:

- **Near-Lossless Accuracy at Extreme Compression**: At **4K**, sSAM v0.4.2 scores **91.18%** (**-0.28 pp** vs Native Full-KV `91.46%`) at **9.89x** KV compression. At **16K**, sSAM v0.4.2 scores **88.41%** (**-0.51 pp** vs Native Full-KV `88.92%`) at **41.28x KV compression** (`21.23 MiB` vs `876.27 MiB`), outperforming all 6 SOTA KV compression baselines by **+55.90 to +77.32 pp**, with **16/16 (100.00%) NIAH** across 4K & 16K and **91.66% vs 86.50%** on 16K global aggregation.
- **True $O(1)$ Peak VRAM & Fastest End-to-End Throughput**: Post-prefill compressors (`SnapKV`, `PyramidKV`, `ExpectedAttention`) still materialize full-sequence KV during prefill, spiking peak VRAM by **+863.6 to +865.5 MiB** (`~15.7 GB`, matching or exceeding Native Full-KV). sSAM v0.4.2 locks peak VRAM flat at **14,667.6 MiB** (**-1,031.8 MiB / -1.01 GiB** vs Native), beats Native Full-KV on fair full-scan prefill (**2,575.2 vs 1,895.2 tok/s, +35.9%**) and decode (**16.65 vs 15.02 tok/s, +10.9%**), and achieves the fastest 13-task wall-clock total time among all 8 architectures (**1,577.8 s, -23.8%** vs Native).

| Architecture (`B=388` slots) | 4K Overall (%) | 16K Overall (%) | 16K NIAH (8) | 16K VT (1) | 16K Agg (2) | 16K QA (2) | 16K Peak VRAM (MiB) | 16K Mean KV (MiB) / Ratio | 16K Full-Scan Prefill (`tok/s`) | 16K Decode (`tok/s`) | 16K Total Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native Full-KV (`DynamicCache`)** | 91.46 | 88.92 | 98.12 | 98.00 | 86.50 | 50.00 | 15,699.5 | 876.27 (`1.00x`) | 1,895.2 | 15.02 | 2,071.2 |
| **sSAM v0.4.2 Full** | **91.18** (`-0.28`) | **88.41** (`-0.51`) | **100.00** | **96.00** | **91.66** | 35.00\* | **14,667.6** (`O(1)`) | **21.23 (`41.28x`)** | **2,575.2 (`+35.9%`)**\*\* | **16.65 (`+10.9%`)** | **1,577.8 (`-23.8%`)** |
| **SnapKV** (NeurIPS 2024) | 40.10 | 32.51 | 26.88 | 40.00 | 33.84 | 50.00 | 15,693.9 (`+863.6`) | 26.58 (`32.96x`) | 1,858.0 | 16.94 | 1,995.8 |
| **PyramidKV** (2024) | 33.81 | 28.33 | 20.62 | 24.00 | 34.66 | 55.00 | 15,693.9 (`+863.6`) | 26.58 (`32.96x`) | 1,855.0 | 16.90 | 2,001.8 |
| **ExpectedAttention** (KVPress) | 26.37 | 13.99 | 1.56 | 4.00 | 32.66 | 50.00 | 15,748.9 (`+865.5`) | 26.58 (`32.96x`) | 1,788.8 | 16.89 | 2,044.5 |
| **StreamingLLM** (ICLR 2024) | 27.38 | 12.81 | 0.31 | 4.00 | 60.00 | 20.00 | 14,625.4 (`O(1)`) | 21.27 (`41.19x`) | 2,604.0 | 16.99 | 1,665.9 |
| **H2O / TOVA** (NeurIPS 2023) | 25.65 | 12.42 | 0.31 | 6.00 | 56.50 | 20.00 | 14,625.5 (`O(1)`) | 21.39 (`40.98x`) | 2,606.2 | 10.72 | 2,117.8 |
| **KnormPress** (EMNLP 2024) | 23.99 | 11.09 | 0.31 | 0.00 | 50.84 | 20.00 | 14,625.3 (`O(1)`) | 21.22 (`41.30x`) | 2,599.6 | 16.48 | 1,687.9 |

<p align="center">
  <img src="assets/figures/fig_l4_7b_ruler_v042_3panel.png" alt="Official NVIDIA/RULER 13-Task Benchmark 3-Panel Comparison for sSAM v0.4.2" width="96%" />
  <br />
  <em>Official NVIDIA/RULER 13-task benchmark on single NVIDIA L4 (Qwen2.5-7B-Instruct BF16, strict equal B=388 physical KV slots): (Left) 16K category scores; (Center) 4K-to-16K scaling trajectory; (Right) 16K KV footprint vs. overall RULER score Pareto frontier.</em>
</p>

> **Honest Limitation & Strict Throughput Accounting**  
> \* **16K Multi-Hop QA Gap**: Under `41.28x` compression (`B=388`), 16K multi-document QA (`35.00%`: `qa_1 40.0%`, `qa_2 30.0%`) trails Native Full-KV (`50.00%`) and post-prefill compressors (`50.0%–55.0%`), while still leading true-$O(1)$ streaming baselines (`20.0%`) by `+15.0 pp`. Bridging low-lexical-overlap cross-paragraph reasoning without sacrificing $O(1)$ peak VRAM is our top next priority alongside `N=50/100` and `32K/64K` sweeps.  
> \*\* **Full-Scan Prefill Methodology**: Reported sSAM prefill throughput (`2,285.4 tok/s` at 4K; `2,575.2 tok/s` at 16K) strictly averages only the **11 full-scan tasks**, deliberately excluding the 2 aggregation fast-path tasks (`cwe`/`fwe`, which would otherwise inflate the 13-task raw arithmetic mean to `6,316.2` / `17,816.5 tok/s`). End-to-end 13-task wall-clock total time (`1,577.8 s` at 16K) captures all overheads transparently.

**v0.4.2 Official RULER Release Artifacts**:
- **English External Technical Report**: [PDF](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.pdf) • [Markdown](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.md) • [DOCX](reports/sSAM_v0.4.2_Official_RULER_External_Report_EN.docx)
- **Additional Publication Figures**: [16K 13-Task Heatmap](assets/figures/fig_l4_7b_ruler_v042_13task_heatmap.png) • [VRAM & Efficiency Breakdown](assets/figures/fig_l4_7b_ruler_v042_efficiency.png)
- **High-Resolution Report Page Screenshots & English Copy**: [`assets/report_screenshots_v042_en/`](assets/report_screenshots_v042_en/) ([`TWEET_COPY_EN.md`](assets/report_screenshots_v042_en/TWEET_COPY_EN.md))
- **Sanitized Raw Telemetry JSON**: [`results/raw/l4_7b_ruler_v042_summary.json`](results/raw/l4_7b_ruler_v042_summary.json)

---

## Spotlight: Single NVIDIA A100 80GB — 72B Dense Model

The most demanding single-GPU validation in sSAM v0.2.1 targets **`Qwen/Qwen2.5-72B-Instruct-GPTQ-Int8`** (80 layers, 8 KV heads, `head_dim=128`, 320.0 MiB FP16 KV per 1K tokens) on a single **NVIDIA A100-SXM4-80GB** (79.25 GiB usable VRAM).

Because the static 72B Int8 weights alone occupy **71.83 GiB (73,555.42 MiB)**, the GPU has only **~7.42 GiB of total remaining headroom** for KV cache, activations, and batching. Under standard PyTorch/Transformers `DynamicCache`, the model **hits CUDA OOM at 32K** — failing to even complete its own native 32K context window.

> **Environment**: NVIDIA A100-SXM4-80GB (79.25 GiB usable) • PyTorch 2.14.1+cu130 • CUDA 13.0 • Transformers 5.24.1 • sSAM v0.2.1 (Rust native backend) • Ring geometry: `sink=4`, `window=512` (physical KV length 533), `chunk=256`.

### 1. Constant-VRAM Scaling from 2K to 2,097,152 Tokens (2M)

Across a **1,024x sequence-length span (2K -> 2M)**, sSAM locks physical GPU KV memory to **166.56 MiB** and total peak VRAM to **74,268.44 -> 74,269.21 MiB (+0.77 MiB total drift)**. At 2M tokens, an equivalent full FP16 KV cache would require **640.0 GiB** — the entire VRAM capacity of an 8x A100 80GB node — yielding a **3,934.6x KV compression ratio** while keeping prefill throughput strictly linear at **645.44 tok/s** and single-token decode steady at **3.71 tok/s**.

| Context Length | Native `DynamicCache` Peak VRAM | Native Prefill (`tok/s`) | sSAM Peak VRAM (MiB) | sSAM Physical KV (MiB) | KV Compression (vs Theoretical) | sSAM Prefill (`tok/s`) / Time | sSAM Decode (`tok/s`) | Rust Index CPU / Host RAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2K** (2,048) | 74,742.18 MiB | 206.21 | 74,268.44 | 166.56 | 3.8x | 653.33 (3.14 s) | 3.71 | — |
| **8K** (8,192) | 76,663.73 MiB | 569.53 | 74,268.48 | 166.56 | 15.4x | 650.12 (12.60 s) | 3.71 | — |
| **16K** (16,384) | 79,227.79 MiB | 490.13 | 74,268.55 | 166.56 | 30.7x | **648.75 (+32.4%)** (25.26 s) | 3.72 | — |
| **32K** (32,768) | **CUDA OOM** (80,080.79) | OOM | 74,268.67 | 166.56 | 61.5x (vs 10 GiB) | 647.78 (50.59 s) | 3.71 | — |
| **64K** (65,536) | Beyond OOM Wall | — | 74,268.92 | 166.56 | 123.0x (vs 20 GiB) | 646.90 (101.31 s) | 3.71 | 20.33 ms / 4.31 MiB |
| **256K** (262,144) | Beyond OOM Wall | — | 74,270.42 | 166.56 | 491.8x (vs 80 GiB) | 646.49 (405.49 s) | 3.71 | 54.21 ms / 15.56 MiB |
| **1M** (1,048,576) | Beyond OOM Wall | — | 74,269.21 | 166.56 | 1,967.3x (vs 320 GiB) | 646.46 (27.03 min) | 3.71 | 89.96 ms / 60.56 MiB |
| **2M** (2,097,152) | Beyond OOM Wall | — | **74,269.21 (+0.77)** | **166.56** | **3,934.6x (vs 640 GiB)** | **645.44** (54.15 min) | **3.71** | **205.16 ms / 120.56 MiB** |

<p align="center">
  <img src="assets/figures/fig_a100_72b_2m_scaling.png" alt="A100 80GB 72B Dense 2M Constant VRAM and Linear Prefill Scaling" width="96%" />
  <br />
  <em>Figure 1: Single NVIDIA A100 80GB with Qwen2.5-72B-Instruct-GPTQ-Int8 (71.83 GiB weights). Native DynamicCache hits CUDA OOM at 32K, whereas sSAM maintains flat O(1) VRAM (+0.77 MiB across 1,024x length) and linear ~646 tok/s prefill up to 2M tokens.</em>
</p>

> **Honest Scope Note**: The 2M (and 4M MoE) runs above validate system-level VRAM stability, linear prefill scaling, and host-side Rust indexing overhead using dynamic YaRN scaling factors; they do not claim semantic reasoning beyond the base model's native or YaRN-extended RoPE capabilities. Exact literal recall is explicitly evaluated next at 32K.

---

### 2. Exact Recall at 32K After 98.43% Physical KV Eviction & Boundary-Heal Ablation

At **32,768 tokens** (where native `DynamicCache` already OOMs on A100 80GB), sSAM evicts **98.43%** of historical KV states (retaining only 533 physical slots = 166.56 MiB) and tests exact needle recovery plus tokenizer boundary-split healing:

| 32K Recall / Ablation Case (98.43% History Evicted) | Baseline (Memory / Heal OFF) | sSAM v0.2.1 (Memory + Heal ON) | Boundary Overrun | Physical KV / Host Index RAM |
| :--- | :---: | :---: | :---: | :---: |
| **Exact 36-char Random UUID Recall** | 0% (Hallucination) | **100% Exact Hit** | 0% | 166.56 MiB / 2.01–2.39 MiB |
| **9-Token Key with Tokenizer Boundary Split** | 0% (Heal OFF fails) | **100% Exact Hit** | 0% | 166.56 MiB / 2.01–2.39 MiB |
| **5-Token Short Key with Tokenizer Boundary Split** | 0% (Prior v0.2.0 baseline fails) | **100% Exact Hit** | 0% | 166.56 MiB / 2.01–2.39 MiB |
| **3x Variable Overwrite (Free-Form Instruction Q&A)** | 0% (Polite refusal prose) | 0% (Polite refusal prose)* | 0% | 166.56 MiB / 2.01–2.39 MiB |

*\*Boundary note: In the 32K free-form instruction Q&A overwrite prompt, the instruction-tuned 72B model emits polite refusal prose on step 1; sSAM's safety gate intentionally refuses to hijack free-form refusal turns (yielding 0% hallucination and 0% overrun). On continuation-style 3x overwrite prompts, sSAM achieves 100% exact latest-value recall on L4 32B (8K), L4 7B (2K), and RTX 3060 7B-4bit (16K).*

---

### 3. Zero-Draft-Model-VRAM Speculative Decoding K-Sweep

Compared against an isomorphic **Fair Ring AR** baseline (`3.71–3.72 tok/s`, identical `4+512` physical geometry), sSAM reuses its CPU suffix index to propose $K \in \{4, 8, 16\}$ draft tokens with **0 MiB draft-model VRAM** (requiring only `+1.25 / +2.50 / +5.00 MiB` temporary KV verification slots and `<1.3 ms` CPU time):

| Workload | Fair Ring AR (`tok/s`) | Best Mode (`K=16`) | sSAM Throughput (`tok/s`) | Speedup vs Fair AR | Mean Accepted Tokens (MAT) | Bit-Exact vs AR | Extra Draft Model VRAM |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Citation QA** (96 tok) | 3.72 | `K=16` Strict Guard | **47.31** | **12.72x** | **15.83** | **100.0%** (0 fallbacks) | **0 MiB** (+5.0 MiB KV slot) |
| **Citation QA** (96 tok) | 3.72 | `K=16` Greedy | **47.23** | **12.70x** | **15.83** | **100.0%** | **0 MiB** (+5.0 MiB KV slot) |
| **Code Completion** (73 tok) | 3.72 | `K=16` Greedy / Strict Guard | **6.53 / 5.91** | **1.76x / 1.59x** | 1.79 / 1.61 | 1.37% / 61.64%* | **0 MiB** (+5.0 MiB KV slot) |
| **Natural Text** (96 tok) | 3.71 | `K=16` Strict Guard / Greedy | **5.02 / 5.01** | **1.35x / 1.35x** | 1.36 / 1.35 | **100.0%** (0 fallbacks) | **0 MiB** (+5.0 MiB KV slot) |

*\*Precision note: On Int8/FP16 batched verification in `code_completion`, low-confidence argmax ties can flip under batched GEMM rounding (`1.37%` raw Greedy match; `61.64%` with Strict Guard and 1 fallback). Both `citation_qa` (12.72x) and `natural_text` (1.35x, zero slowdown) remain 100.0% bit-exact across every K=4/8/16 sweep point.*

<p align="center">
  <img src="assets/figures/fig_a100_72b_spec_ksweep.png" alt="A100 80GB 72B Dense Speculative Decoding K-Sweep" width="90%" />
  <br />
  <em>Figure 2: Single NVIDIA A100 80GB 72B Dense speculative decoding K-sweep (K=4, 8, 16) vs Fair Ring AR baseline across citation QA, code completion, and natural text with zero auxiliary draft model.</em>
</p>

---

### 4. Continuous Batching Under Tight 7.42 GiB Headroom (`B=1..8`)

At `L=4,096` prompt length and `W=256` physical ring window (max physical KV length 260), sSAM's chunked continuous batching engine outperforms native full-KV `DynamicCache` throughput at **every concurrent batch size `B=1, 2, 4`**, breaks the **native `B=8` CUDA OOM wall**, and achieves **100% concurrent exact UUID recall (15/15 requests)**:

| Batch Size | Native `DynamicCache` KV / Peak VRAM | Native Throughput (`tok/s`) | sSAM KV / Peak VRAM | sSAM Throughput (`tok/s`) | Host Rust Index RAM | Concurrent UUID Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B=1** | 1,287.2 MiB / 75,457.0 MiB | 1.88 | **81.25 MiB** / 74,272.2 MiB | **1.89 (+0.5%)** | 0.30 MiB | **1/1 (100%)** |
| **B=2** | 2,574.4 MiB / 76,885.4 MiB | 2.97 | **162.50 MiB** / 74,516.8 MiB | **3.08 (+3.7%)** | 0.60 MiB | **2/2 (100%)** |
| **B=4** | 5,148.8 MiB / 79,742.2 MiB | 4.15 | **325.00 MiB** / 74,681.0 MiB | **4.42 (+6.5%)** | 1.20 MiB | **4/4 (100%)** |
| **B=8** | **CUDA OOM** (80,007.3 MiB) | OOM | **650.00 MiB** / **75,658.3 MiB** | **5.19 (Breaks OOM)** | **2.41 MiB** | **8/8 (100%)** |

<p align="center">
  <img src="assets/figures/fig_a100_72b_continuous_batching.png" alt="A100 80GB 72B Dense Continuous Batching B=1 to B=8" width="96%" />
  <br />
  <em>Figure 3: Single NVIDIA A100 80GB 72B Dense continuous batching (L=4096, W=256). sSAM compresses KV by 15.8x, beats native throughput across B=1..4, breaks the native B=8 CUDA OOM wall at 5.19 tok/s, and achieves 100% concurrent UUID recall.</em>
</p>

---

## Cross-Tier Hardware Scaling

Beyond the flagship 72B dense run, sSAM v0.2.1 has been validated end-to-end across sparse MoE 4M scaling on A100 80GB, mid-tier cloud L4 24GB (including hardened zero-source black-box wheels), and consumer 6GB GPUs. See [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md) for all complete data tables.

### Single A100 80GB — 30B-A3B MoE (BF16) to 4,194,304 Tokens (4M)

- **Constant VRAM to 4M**: Native `DynamicCache` hits CUDA OOM at **256K** (`74,491.9 MiB`); sSAM completes **4,194,304 tokens (4M)** in **17.79 min** at **3,929.96 tok/s** with physical KV locked at **97.97 MiB** (vs 384.0 GiB native = **4,013.6x** compression, peak VRAM drift `+32.05 MiB` across 2,048x length).
- **277.6x Rust Acceleration**: At 64K tokens on cloud host CPU, Rust index build + query drops from `1,840.41 ms / 42.49 MiB` (pure Python) to **`6.63 ms / 5.82 MiB`** (**277.61x faster**, **7.31x smaller**); 4M tokens takes just `403.88 ms / 240.56 MiB`.
- **9.33x Speculative & B=32 Batching**: `citation_qa` reaches **58.89 tok/s (9.33x, 100% bit-exact)** at `K=16`; continuous batching scales to **B=32 (`20.46 tok/s`, native OOM)** with 32-tenant Rust memory of only `9.63 MiB`.

<p align="center">
  <img src="assets/figures/fig_a100_30b_a3b_4m_scaling.png" alt="A100 80GB 30B-A3B MoE 4M Scaling" width="96%" />
  <br />
  <em>Figure 4: Single A100 80GB with Qwen3-30B-A3B-Instruct-2507 (BF16). Native OOMs at 256K; sSAM runs linearly to 4M tokens (~4,000 tok/s, 4,013.6x KV compression).</em>
</p>

<p align="center">
  <img src="assets/figures/fig_a100_30b_a3b_spec_ksweep.png" alt="A100 80GB 30B-A3B MoE Speculative K-Sweep" width="88%" />
  <br />
  <em>Figure 5: Single A100 80GB 30B-A3B MoE zero-VRAM speculative K-sweep reaching 9.33x (58.89 tok/s, 100% bit-exact) on citation QA.</em>
</p>

---

### Single NVIDIA L4 24GB — Audited Hardened Black-Box Wheel (`Qwen2.5-14B-Instruct-1M`, 4-bit)

To verify that binary hardening and zero-source packaging introduce **zero runtime regression**, we executed the full 4-experiment suite directly against the compiled 2-binary black-box Linux wheel (`cp313`, 0 business `.py` files, strictly 14 public APIs) on a single **NVIDIA L4 24GB** (`22.03 GiB` usable):

- **256K Constant VRAM**: Native hits **CUDA OOM at 64K** (`21.98 GiB`); black-box sSAM runs to **256K** with **+2.26 MiB** VRAM drift (`9,720.4 -> 9,722.7 MiB`), **1,004.4x** KV compression (`48.94 MiB` vs 48.0 GiB), linear **`1,004.7 tok/s`** prefill (**2.31x** faster than native 48K), and **`11.50 tok/s`** steady decode (**1.89x** faster than native 48K).
- **Zero-Draft-Model-VRAM Speculative Decoding**: `citation_qa` reaches **95.80 tok/s (8.53x fast)** and **93.53 tok/s (8.33x strict)**; `code_completion` reaches **55.30 tok/s (4.93x strict)** — all 12 citation/code configurations **100% bit-exact** with **+0.0 MiB** extra VRAM over the isomorphic ring baseline.
- **Continuous Batching (`B=8`)**: Saves **7.59 GiB VRAM** (`10,265.0` vs `18,040.7 MiB`), compresses KV **15.86x** (`390.0` vs `6,184.5 MiB`), beats native throughput (`8.04 vs 7.70 tok/s`, **+4.4%**), and delivers **15/15 (100%)** concurrent UUID recall.

<p align="center">
  <img src="assets/figures/fig_l4_14b_blackbox_vram_prefill.png" alt="L4 24GB Hardened Black-Box VRAM and Prefill" width="96%" />
  <br />
  <em>Figure 6: NVIDIA L4 24GB verified strictly via the hardened 2-binary black-box wheel — native OOM at 64K vs sSAM constant VRAM and ~1,005 tok/s linear prefill to 256K.</em>
</p>

<p align="center">
  <img src="assets/figures/fig_l4_14b_blackbox_spec_speedup.png" alt="L4 24GB Hardened Black-Box Speculative Speedup" width="88%" />
  <br />
  <em>Figure 7: NVIDIA L4 24GB black-box zero-extra-VRAM speculative decoding reaching 8.53x fast / 8.33x strict on citation QA and 4.93x on code completion.</em>
</p>

<p align="center">
  <img src="assets/figures/fig_l4_14b_blackbox_batching.png" alt="L4 24GB Hardened Black-Box Continuous Batching" width="96%" />
  <br />
  <em>Figure 8: NVIDIA L4 24GB black-box continuous batching (B=1..8) saving 7.59 GiB VRAM while outperforming native throughput with 100% concurrent UUID recall.</em>
</p>

---

## Architecture at a Glance

```text
                        ┌──────────────────────────────────────────────────────┐
                        │           Incoming Long-Context Token Stream         │
                        └──────────────────────────┬───────────────────────────┘
                                                   │
                 ┌─────────────────────────────────┴─────────────────────────────────┐
                 ▼                                                                   ▼
┌─────────────────────────────────────────┐       ┌──────────────────────────────────────────────┐
│        GPU: O(1) Physical Ring KV       │       │      Host CPU: O(n) Symbolic Index Engine    │
│  • Fixed Sink + Local Window Buffers    │       │  • Worst-case linear-time construction (Rust)│
│  • In-place writes, zero concat jitter  │       │  • Recency-aware literal memory tracking     │
│  • O(L) linear chunked prefill          │       │  • Tokenizer boundary-split healing          │
│  • Native PyTorch / HF 4.48–5.40+       │       │  • 0 MiB extra GPU VRAM (60 MiB RAM @ 1M)    │
└────────────────────┬────────────────────┘       └──────────────────────┬───────────────────────┘
                     │                                                   │
                     │         ┌─────────────────────────────────────────┴─────────────┐
                     │         ▼                                                       ▼
                     │  ┌───────────────────────────────┐        ┌───────────────────────────────────┐
                     │  │ Bounded Symbolic Compensation │        │ Zero-VRAM Speculative Proposal    │
                     │  │ Probability-space mixing      │        │ Proposes K-token drafts from CPU  │
                     │  │ Provable per-step CE bound    │        │ Single GPU forward parallel verify│
                     │  └──────────────┬────────────────┘        │ Strict Guard & lossless sampling  │
                     │                 │                         └────────────────┬──────────────────┘
                     └─────────────────┴────────────────────┬─────────────────────┘
                                                            ▼
                                       ┌─────────────────────────────────────────┐
                                       │  Verified Output Tokens / Batching API  │
                                       │  HF Transformers • vLLM V1 Adapter      │
                                       └─────────────────────────────────────────┘
```

### Design Pillars

1. **Physical $O(1)$ Ring KV Cache**: Allocates fixed-size sink and sliding-window tensors once per sequence or slot, eliminating tensor reallocation fragmentation and turning attention prefill cost from $O(L^2)$ into strictly linear $O(L)$.
2. **Mathematically Bounded Exact Symbolic Recall**: Instead of unconstrained logit heuristics that can corrupt distribution tails, sSAM applies bounded probability-space compensation with a provable per-step cross-entropy upper bound, restoring evicted exact identifiers, latest-value updates, and tokenizer boundary splits with zero extra GPU memory.
3. **Zero-Draft-Model-VRAM Speculative Decoding**: Reuses the same CPU symbolic state to propose $K$-step continuations verified in one GPU forward pass (0 MiB auxiliary draft weights, only small temporary KV verification slack). Supports both deterministic verification (with optional Strict Guard protection against low-confidence tie-break flips) and mathematically lossless stochastic speculative sampling under full KV.
4. **Drop-In Ecosystem Compatibility**: Requires zero custom CUDA kernels by default, integrates cleanly with Hugging Face `transformers` (`4.48`–`5.40+`) via a compact 14-symbol public API, and includes a standardized vLLM V1 adapter layer.

---

## Honest Boundaries & Known Limitations

We believe transparent engineering boundaries are essential for productive research dialogue. Based on our v0.2 evaluations, sSAM has four explicitly documented limitations:

1. **Zero-Lexical-Overlap Abstract Reasoning (NoLiMA 24-Question Suite)**: sSAM maintains **0 false triggers**, confirming it never corrupts abstract inference. However, uniform 100% physical KV eviction across all attention heads lowers non-literal associative recall from `37.5%` to `25.0%` (whereas selective retrieval-head retention preserves `41.7%` losslessly). Hybrid semantic-literal KV retention is a primary focus for v0.3.
2. **Multi-GPU Cluster Co-Design**: Single-GPU continuous batching already outperforms native full-KV baselines across all batch sizes on A100 72B, L4 14B, and RTX 3060. Reaching peak cluster-scale multi-GPU serving efficiency still requires deeper kernel co-design with fused ring-window attention, PagedAttention, and CUDA Graphs.
3. **Free-Form Refusal & Short-Context Full-KV Races**: In non-continuation Q&A prompts where an instruction-tuned model initiates a polite refusal on step 1, the safety gate deliberately avoids hijacking the turn (preserving conversational fluency at the cost of non-intervention). Additionally, on short-context code completion where full KV easily fits in VRAM, vectorized substring lookup (e.g., HF Prompt Lookup Decoding at `2.68x`) can outpace default-threshold greedy sSAM (`1.41x–2.12x`), whereas sSAM's lossless stochastic sampling beats PLD by `+12.9%` on citation QA (`3.10x vs 2.75x`).
4. **RoPE Extrapolation, Precision & Architecture Scope**: sSAM does not extend a base model's intrinsic RoPE/YaRN semantic generalization beyond its trained/scaled window; low-precision (`INT8`/`INT4`/`BF16`) batched speculative verification can exhibit argmax tie-break drift on low-confidence tokens (mitigated via Strict Guard or full-KV stochastic sampling); current support targets standard Decoder-only Transformer attention (`MHA`/`GQA`/`MLA`) and does not yet cover hybrid SSM/Mamba recurrent layers.

---

## Independent Black-Box Verification & Security Audit

External labs and engineering teams can independently verify sSAM's claims on their own air-gapped GPUs and local weights using our **hardened black-box evaluation kit** — with zero source disclosure and zero external network access.

Every release artifact passes an automated **Five-Gate Security Audit** before distribution:

- **Gate 1 (Archive Hygiene)**: Exactly 2 stripped compiled native extensions, minimal package entry point and `.pyi` type stub, zero business `.py`/`.c`/`.rs` source files.
- **Gate 2 (Section Audit)**: `readelf -S` confirms **0 `.debug_*`** and **0 `.comment`** sections across all binaries.
- **Gate 3 (Symbol Whitelist)**: `nm -D --defined-only` confirms strict module entry-point-only exports with zero internal symbol leakage.
- **Gate 4 (Static & Reflection Audit)**: Zero leaked internal symbols, variable names, numeric constants, or build paths across static `strings` and live runtime reflection.
- **Gate 5 (Air-Gapped Container Forensics)**: Flattened minimal-layer (2-layer OCI: rootfs + 32 B empty metadata layer) pure-UTC (`Z`) image, non-root `UID 1000`, `0` SUID/SGID binaries, root-owned read-only evaluation directory, 100% `RECORD` SHA256 integrity, passing all 7 automated black-box checks (A–G) under `--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true`.

See [`docs/BLACKBOX_VERIFICATION.md`](docs/BLACKBOX_VERIFICATION.md), [`harness/`](harness/), [`results/raw/`](results/raw/), [`scripts/verify_benchmark_tables.py`](scripts/verify_benchmark_tables.py), [`SECURITY.md`](SECURITY.md), and [`artifacts/SHA256SUMS.txt`](artifacts/SHA256SUMS.txt) for audit methodology, raw JSON logs, and upcoming invite-only hosted API evaluation access. Public v0.2.1 binary downloads have been retired.

---

## Open Research Directions & Collaboration

We actively welcome discussions, critiques, joint benchmarks, and research collaborations with investigators and engineers working on:

1. **Hybrid Semantic-Literal KV Compression**: Combining retrieval-head-aware sparse KV retention with CPU symbolic indexing to close the zero-lexical-overlap (NoLiMA-style) gap while preserving $O(1)$ memory budgets.
2. **Serving Engine & Kernel Integration**: Co-designing ring-window eviction and zero-VRAM speculative verification with vLLM V1, SGLang, PagedAttention, and CUDA Graph capture across multi-GPU tensor-parallel deployments.
3. **Quantized Batched Verification Determinism**: Analyzing and mitigating low-bit (`INT4`/`INT8`/`FP8`) GEMM tie-break divergence during multi-token speculative verification.
4. **Multi-Tenant Agentic & RAG State Sharing**: Scaling compact Rust CPU suffix graphs across hundreds of concurrent long-lived agent sessions with shared document prefixes.

### Get in Touch

- **Direct Email**: **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)** — feel free to reach out for technical discussions, academic/industrial collaboration, or requesting early access to the upcoming invite-only hosted API evaluation endpoint.
- **GitHub Issues**: Use the [Black-Box Evaluation Kit Request](.github/ISSUE_TEMPLATE/blackbox_eval_request.yml) or [Research Discussion & Benchmark Feedback](.github/ISSUE_TEMPLATE/research_discussion.yml) templates.

---

## Citation

If you reference sSAM benchmarks, architectural concepts, or evaluation results in your research or engineering reports, please cite:

```bibtex
@misc{ssam2026inference,
  title  = {sSAM: Constant-VRAM Long-Context Inference, Exact Symbolic Recall, and Zero-VRAM Speculative Decoding},
  author = {sSAM Research},
  year   = {2026},
  url    = {https://github.com/mtj5576-tech/ssam-inference},
  note   = {v0.2.1 Technical Evaluation and Hardware Benchmark Showcase}
}
```
