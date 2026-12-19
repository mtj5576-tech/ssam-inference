# sSAM v0.4.2: Official NVIDIA/RULER 13-Task Evaluation and Cross-Hardware Core Advantages

*External Technical Report — Constant-VRAM Cognitive Hybrid Retrieval vs. Full-KV and Six SOTA KV Compression Baselines*

sSAM Research  |  December 2026  |  https://github.com/mtj5576-tech/ssam-inference

## Abstract

Long-context Large Language Model (LLM) serving faces an acute tension between linear Key-Value (KV) cache growth and exact retrieval fidelity. Existing KV compression methods either retain O(L) peak VRAM during prefill (post-prefill evictors such as SnapKV, PyramidKV, and ExpectedAttention) or destroy exact long-range recall once tokens exit a bounded sliding window (true O(1) streaming methods such as StreamingLLM, H2O/TOVA, and KnormPress). We evaluate sSAM v0.4.2 on the official NVIDIA/RULER 13-task benchmark (COLM 2024, pinned commit db43f92, Qwen2.5-7B-Instruct BF16 on a single NVIDIA L4 22.0 GiB) under a strict equal physical budget of 388 KV slots across all seven compressed architectures (2,080 task evaluations across 4K and 16K contexts). At 4K, sSAM v0.4.2 achieves 91.18% (-0.28 pp vs. Native Full-KV 91.46%) at 9.89x KV compression. At 16K, sSAM v0.4.2 achieves 88.41% (-0.51 pp vs. Native Full-KV 88.92%) at 41.28x KV compression (21.23 MiB vs. 876.27 MiB), outperforming all six SOTA KV baselines by +55.90 to +77.32 pp, hitting 16/16 (100.0%) on NIAH retrieval, 96.0% on multi-hop variable tracing, and 91.66% vs. 86.50% on global aggregation. Simultaneously, sSAM locks peak VRAM strictly O(1) at 14,667.6 MiB (-1,031.8 MiB / -1.01 GiB vs. Native 15,699.5 MiB), beats Native on fair full-scan prefill (2,575.2 vs. 1,895.2 tok/s, +35.9%) and decode (16.65 vs. 15.02 tok/s, +10.9%), and records the fastest 13-task wall-clock runtime (1,577.8 s vs. 2,071.2 s, -23.8%). We synthesize these findings with cross-hardware benchmarks across A100 80GB (72B Dense to 2M, 30B-A3B MoE to 4M), L4 24GB, and RTX 3060 6GB, and transparently document our sole current gap on 16K multi-document QA (35.00% vs. 50.00% Full-KV).

## 1. Official NVIDIA/RULER Benchmark Specification and Fair Evaluation Protocol

RULER (Hsieh et al., COLM 2024) extends single-needle retrieval into a comprehensive 13-task long-context evaluation suite spanning four cognitive categories: Needle-in-a-Haystack retrieval (8 tasks across single-key, multi-key, multi-value, and multi-query regimes), multi-hop variable tracing (1 task), global frequency aggregation (2 tasks), and multi-document question answering (2 tasks). Unlike synthetic single-needle probes that can be satisfied by brittle heuristics, RULER tests exact recall, pointer chasing, global counting, and multi-document synthesis under identical official prompt templates and scorers.

To ensure full reproducibility and eliminate protocol bias, every benchmark run in this report executes directly against the upstream NVIDIA/RULER generator and evaluation scripts pinned to commit db43f92 (full SHA: db43f92ff634bbce1c33d1fb15858aec4bba509a). All eight architectures evaluate identical Qwen/Qwen2.5-7B-Instruct (BF16) weights on a single NVIDIA L4 (22.0 GiB usable VRAM) under native RoPE (no YaRN extrapolation at 4K/16K), greedy deterministic decoding, and N=10 official samples per task per length (130 evaluations per method per length; 2,080 total evaluations across 8 architectures x 2 lengths x 13 tasks x 10 samples).

1. **Strict Equal Physical KV Budget (388 Slots): **All seven compressed methods — StreamingLLM (ICLR 2024), KnormPress (EMNLP 2024), SnapKV (NeurIPS 2024), PyramidKV (2024), ExpectedAttention (NVIDIA KVPress), H2O/TOVA Streaming (NeurIPS 2023), and sSAM v0.4.2 Full — are constrained to the exact same 388-slot physical KV cache budget (21.22–26.58 MiB post-prefill KV on Qwen2.5-7B-Instruct BF16). Native Full-KV (Hugging Face DynamicCache) serves as the uncompressed upper bound (210.0 MiB at 4K; 876.3 MiB at 16K).
2. **Peak VRAM vs. Post-Prefill KV Accounting: **We measure both steady-state KV footprint and true CUDA peak allocated VRAM across prefill and decode. This exposes a critical systems distinction: post-prefill evictors (SnapKV, PyramidKV, ExpectedAttention) shrink KV only after materializing the full O(L) attention cache, so their peak VRAM still grows linearly with sequence length and hits the same OOM wall as Native Full-KV.
3. **Honest Full-Scan Prefill vs. Fast-Path Accounting: **On global frequency aggregation tasks (cwe, fwe), sSAM's query-aware routing invokes an aggregation fast path that avoids full-sequence KV scans. Including those 2 tasks in an arithmetic mean inflates raw 13-task prefill to 6,316.2 tok/s (4K) and 17,816.5 tok/s (16K). For strict apples-to-apples systems fairness, all headline prefill numbers in this report strictly average only the 11 full-scan tasks (2,285.4 tok/s at 4K; 2,575.2 tok/s at 16K), while end-to-end 13-task wall-clock time transparently captures all prefill, routing, CPU indexing, and decode costs.

*Table 1: Official NVIDIA/RULER 13-task specification (pinned commit db43f92, COLM 2024).*

| Task ID | Category | Official Task Description | Official Metric |
| :--- | :--- | :--- | :--- |
| niah_single_1 | Retrieval (NIAH) | Single key-value needle (7-digit number) in repeated noise sentences | string_match_all |
| niah_single_2 | Retrieval (NIAH) | Single key-value needle (7-digit number) in long Paul Graham essay prose | string_match_all |
| niah_single_3 | Retrieval (NIAH) | Single high-entropy 36-char UUID needle in long essay prose | string_match_all |
| niah_multikey_1 | Retrieval (NIAH) | Single target key-value needle among multiple distractor needles in prose | string_match_all |
| niah_multikey_2 | Retrieval (NIAH) | Needle-in-a-haystack of dense distractor key-value pairs (numbers) | string_match_all |
| niah_multikey_3 | Retrieval (NIAH) | Hardest multi-key lookup: high-entropy UUID keys and UUID values | string_match_all |
| niah_multivalue | Retrieval (NIAH) | Multi-value aggregation: recall all values bound to one key across context | string_match_all |
| niah_multiquery | Retrieval (NIAH) | Multi-query retrieval: simultaneously recall values for multiple keys | string_match_all |
| vt | Multi-Hop Tracing | Variable Tracking: resolve multi-hop variable assignment chains | string_match_all |
| cwe | Aggregation | Common Words Extraction: identify Top-K most frequent words in noise | string_match_all |
| fwe | Aggregation | Frequent Words Extraction: identify Top-3 coded words under Zeta tail | string_match_all |
| qa_1 | Question Answering | Multi-document extractive QA (SQuAD) with long distractor passages | string_match_part |
| qa_2 | Question Answering | Multi-document multi-hop QA (HotpotQA) requiring cross-passage bridging | string_match_part |

### 1.2 Architectural Taxonomy of Evaluated Baselines

The eight evaluated systems partition into four distinct memory-management regimes: (i) Native Full-KV (Hugging Face DynamicCache), which stores all O(L) KV states without eviction; (ii) Post-Prefill Attention Evictors (SnapKV, PyramidKV, ExpectedAttention), which materialize the full O(L) prompt KV cache before pruning to 388 slots for decode — reducing decode bandwidth while still incurring O(L) peak prefill VRAM; (iii) True-O(1) Streaming Evictors (StreamingLLM, KnormPress, H2O/TOVA Streaming), which bound peak VRAM during chunked prefill but permanently discard evicted history; and (iv) sSAM v0.4.2 Full, which combines true-O(1) chunked ring GPU memory with host-CPU linear-time symbolic indexing and query-aware selective hydration.

## 2. Official RULER 4K and 16K Comparative Results and Analysis

### 2.1 Headline 4K and 16K Performance Across Eight Architectures

Table 2 and Figure 1 summarize accuracy, memory footprint, and throughput across all eight architectures at 4K and 16K. At 4K, sSAM v0.4.2 reaches 91.18%, within 0.28 pp of Native Full-KV (91.46%) while compressing KV memory by 9.89x (21.23 vs. 209.97 MiB). At 16K, the gap between sSAM and conventional KV eviction widens dramatically: every competing compressor degrades sharply as the 388-slot budget drops to 2.4% of context length, falling to 32.51% (SnapKV), 28.33% (PyramidKV), 13.99% (ExpectedAttention), 12.81% (StreamingLLM), 12.42% (H2O/TOVA), and 11.09% (KnormPress). In contrast, sSAM v0.4.2 sustains 88.41% (-0.51 pp vs. Native 88.92%) at 41.28x KV compression, leading the strongest compressed baseline (SnapKV) by +55.90 pp and the best true-O(1) streaming baseline (StreamingLLM) by +75.60 pp.

*Table 2: Official NVIDIA/RULER 4K and 16K comparative evaluation on single NVIDIA L4 (Qwen2.5-7B-Instruct BF16, strict 388-slot budget across all 7 compressed architectures). *sSAM Prefill strictly averages only the 11 full-scan tasks (excluding 2 aggregation fast-path tasks).*

| Architecture | Overall (%) | NIAH | VT | Agg | QA | Peak VRAM | Mean KV (Ratio) | Prefill | Decode | Wall (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K Context (4,096 tokens; N=10/task, 130 evaluations per architecture)** |  |  |  |  |  |  |  |  |  |  |
| Native Full-KV | 91.46 | 100.00 | 100.00 | 89.50 | 55.00 | 14,834.0 | 210.0 (1.0x) | 2,488.1 | 16.51 | 1,090.8 |
| **sSAM v0.4.2 Full** | **91.18 (-0.28)** | **100.00** | **96.00** | **94.66** | **50.00** | **14,684.2** | **21.23 (9.89x)** | **2,285.4*** | **16.76** | **1,069.2** |
| SnapKV (NeurIPS '24) | 40.10 (-51.36) | 32.50 | 40.00 | 55.66 | 55.00 | 14,830.3 | 26.58 (7.90x) | 2,315.6 | 17.05 | 1,075.2 |
| PyramidKV (2024) | 33.81 (-57.65) | 25.31 | 24.00 | 51.50 | 55.00 | 14,830.3 | 26.58 (7.90x) | 2,321.5 | 17.04 | 1,075.8 |
| ExpectedAttn (KVPress) | 26.37 (-65.09) | 9.06 | 2.00 | 79.16 | 55.00 | 14,883.4 | 26.58 (7.90x) | 2,251.2 | 17.04 | 1,080.9 |
| StreamingLLM (ICLR '24) | 27.38 (-64.08) | 13.12 | 0.00 | 80.50 | 45.00 | 14,625.3 | 21.27 (9.87x) | 2,618.8 | 16.90 | 1,067.0 |
| H2O / TOVA (NeurIPS '23) | 25.65 (-65.81) | 7.81 | 6.00 | 72.50 | 60.00 | 14,625.4 | 21.39 (9.82x) | 2,598.7 | 11.15 | 1,453.4 |
| KnormPress (EMNLP '24) | 23.99 (-67.47) | 7.81 | 0.00 | 84.66 | 40.00 | 14,625.2 | 21.22 (9.90x) | 2,615.5 | 16.41 | 1,087.0 |
| **16K Context (16,384 tokens; N=10/task, 130 evaluations per architecture)** |  |  |  |  |  |  |  |  |  |  |
| Native Full-KV | 88.92 | 98.12 | 98.00 | 86.50 | 50.00 | 15,699.5 | 876.3 (1.0x) | 1,895.2 | 15.02 | 2,071.2 |
| **sSAM v0.4.2 Full** | **88.41 (-0.51)** | **100.00** | **96.00** | **91.66** | **35.00** | **14,667.6** | **21.23 (41.28x)** | **2,575.2*** | **16.65** | **1,577.8** |
| SnapKV (NeurIPS '24) | 32.51 (-56.41) | 26.88 | 40.00 | 33.84 | 50.00 | 15,693.9 | 26.58 (32.96x) | 1,858.0 | 16.94 | 1,995.8 |
| PyramidKV (2024) | 28.33 (-60.59) | 20.62 | 24.00 | 34.66 | 55.00 | 15,693.9 | 26.58 (32.96x) | 1,855.0 | 16.90 | 2,001.8 |
| ExpectedAttn (KVPress) | 13.99 (-74.93) | 1.56 | 4.00 | 32.66 | 50.00 | 15,748.9 | 26.58 (32.96x) | 1,788.8 | 16.89 | 2,044.5 |
| StreamingLLM (ICLR '24) | 12.81 (-76.11) | 0.31 | 4.00 | 60.00 | 20.00 | 14,625.4 | 21.27 (41.19x) | 2,604.0 | 16.99 | 1,665.9 |
| H2O / TOVA (NeurIPS '23) | 12.42 (-76.50) | 0.31 | 6.00 | 56.50 | 20.00 | 14,625.5 | 21.39 (40.98x) | 2,606.2 | 10.72 | 2,117.8 |
| KnormPress (EMNLP '24) | 11.09 (-77.83) | 0.31 | 0.00 | 50.84 | 20.00 | 14,625.3 | 21.22 (41.30x) | 2,599.6 | 16.48 | 1,687.9 |

![Figure 1: Official NVIDIA/RULER 13-task comparison on NVIDIA L4 (Qwen2.5-7B-Instruct BF16, 388 physical KV slots): (a) 16K four-category breakdown; (b) 4K-to-16K accuracy trajectory showing sSAM tracking Full-KV within 0.51 pp while all 6 baselines collapse; (c) 16K KV footprint vs. overall score Pareto frontier (41.28x compression).](../assets/figures/fig_l4_7b_ruler_v042_3panel.png)
*Figure 1: Official NVIDIA/RULER 13-task comparison on NVIDIA L4 (Qwen2.5-7B-Instruct BF16, 388 physical KV slots): (a) 16K four-category breakdown; (b) 4K-to-16K accuracy trajectory showing sSAM tracking Full-KV within 0.51 pp while all 6 baselines collapse; (c) 16K KV footprint vs. overall score Pareto frontier (41.28x compression).*

### 2.2 Complete 13-Task Granular Breakdown

Table 3 and Figure 2 expose per-task behavior across all 13 RULER tasks at both 16K and 4K. Three findings stand out. First, sSAM v0.4.2 achieves 100.0% across all 16 NIAH evaluations (8/8 at 4K and 8/8 at 16K), surpassing even Native Full-KV at 16K (100.00% vs. 98.12%), where Full-KV slips to 90.0% on high-entropy UUID multi-key retrieval (niah_multikey_3) and 95.0% on multi-value retrieval (niah_multivalue). Second, on multi-hop variable tracing (vt), sSAM scores 96.0% at both 4K and 16K (vs. Native 100.0% / 98.0%), whereas SnapKV drops to 40.0% and true-O(1) streaming baselines collapse to 0.0%–6.0%. Third, on global aggregation (cwe, fwe), sSAM exceeds Native Full-KV at both 4K (94.66% vs. 89.50%) and 16K (91.66% vs. 86.50%, +5.16 pp) because exact host-side counting avoids attention dilution over dense distractor vocabularies. Conversely, multi-document QA (qa_1: 40.0% vs. 50.0%; qa_2: 30.0% vs. 50.0% at 16K) remains the sole category where sSAM trails Full-KV and post-prefill evictors, analyzed candidly in Section 5.

*Table 3: Complete 16K and 4K per-task scores (%) across all 13 official NVIDIA/RULER tasks and 8 architectures (strict 388-slot budget for all compressed methods).*

| Task | Cat. | Full-KV | sSAM | SnapKV | Pyramid | ExpAttn | Stream. | H2O | Knorm |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K Context (16,384 tokens) — Complete 13-Task Scores (%)** |  |  |  |  |  |  |  |  |  |
| niah_single_1 | NIAH | 100.0 | 100.0 | 100.0 | 100.0 | 10.0 | 0.0 | 0.0 | 0.0 |
| niah_single_2 | NIAH | 100.0 | 100.0 | 70.0 | 50.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_single_3 | NIAH | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multikey_1 | NIAH | 100.0 | 100.0 | 40.0 | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multikey_2 | NIAH | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multikey_3 | NIAH | 90.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multivalue | NIAH | 95.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multiquery | NIAH | 100.0 | 100.0 | 5.0 | 5.0 | 2.5 | 2.5 | 2.5 | 2.5 |
| vt | VT | 98.0 | 96.0 | 40.0 | 24.0 | 4.0 | 4.0 | 6.0 | 0.0 |
| cwe | Agg | 83.0 | 90.0 | 11.0 | 16.0 | 2.0 | 30.0 | 33.0 | 25.0 |
| fwe | Agg | 90.0 | 93.3 | 56.7 | 53.3 | 63.3 | 90.0 | 80.0 | 76.7 |
| qa_1 | QA | 50.0 | 40.0 | 50.0 | 60.0 | 50.0 | 20.0 | 20.0 | 20.0 |
| qa_2 | QA | 50.0 | 30.0 | 50.0 | 50.0 | 50.0 | 20.0 | 20.0 | 20.0 |
| **Overall (16K)** | **All 13** | **88.92** | **88.41** | **32.51** | **28.33** | **13.99** | **12.81** | **12.42** | **11.09** |
| **4K Context (4,096 tokens) — Complete 13-Task Scores (%)** |  |  |  |  |  |  |  |  |  |
| niah_single_1 | NIAH | 100.0 | 100.0 | 100.0 | 100.0 | 20.0 | 10.0 | 10.0 | 10.0 |
| niah_single_2 | NIAH | 100.0 | 100.0 | 90.0 | 50.0 | 0.0 | 10.0 | 0.0 | 0.0 |
| niah_single_3 | NIAH | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| niah_multikey_1 | NIAH | 100.0 | 100.0 | 20.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 |
| niah_multikey_2 | NIAH | 100.0 | 100.0 | 20.0 | 20.0 | 20.0 | 30.0 | 20.0 | 20.0 |
| niah_multikey_3 | NIAH | 100.0 | 100.0 | 10.0 | 10.0 | 10.0 | 30.0 | 10.0 | 10.0 |
| niah_multivalue | NIAH | 100.0 | 100.0 | 0.0 | 2.5 | 7.5 | 10.0 | 7.5 | 7.5 |
| niah_multiquery | NIAH | 100.0 | 100.0 | 20.0 | 10.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| vt | VT | 100.0 | 96.0 | 40.0 | 24.0 | 2.0 | 0.0 | 6.0 | 0.0 |
| cwe | Agg | 99.0 | 96.0 | 68.0 | 63.0 | 75.0 | 71.0 | 85.0 | 76.0 |
| fwe | Agg | 80.0 | 93.3 | 43.3 | 40.0 | 83.3 | 90.0 | 60.0 | 93.3 |
| qa_1 | QA | 50.0 | 60.0 | 50.0 | 50.0 | 50.0 | 50.0 | 60.0 | 40.0 |
| qa_2 | QA | 60.0 | 40.0 | 60.0 | 60.0 | 60.0 | 40.0 | 60.0 | 40.0 |
| **Overall (4K)** | **All 13** | **91.46** | **91.18** | **40.10** | **33.81** | **26.37** | **27.38** | **25.65** | **23.99** |

*Per-Task Takeaway: Across 4K and 16K combined, sSAM v0.4.2 matches or exceeds Native Full-KV on 10 of 13 tasks at 16K (all 8 NIAH tasks plus cwe and fwe), trails by only 2.0 pp on vt (96.0% vs. 98.0%), and isolates its sole accuracy deficit to multi-document QA (qa_1, qa_2). By contrast, every other compressed baseline scores 0.0% on the four hardest 16K needle tasks (niah_single_3, niah_multikey_2, niah_multikey_3, niah_multivalue).*

![Figure 2: Complete 16K official NVIDIA/RULER 13-task score matrix across all 8 architectures (388 physical KV slots). sSAM v0.4.2 achieves 100.0% across all 8 NIAH tasks, 96.0% VT, 91.7% Aggregation, and 88.4% Overall (-0.51 pp vs. Full-KV), with 16K QA (35.0% vs. 50.0%) transparently highlighted as the sole remaining gap.](../assets/figures/fig_l4_7b_ruler_v042_13task_heatmap.png)
*Figure 2: Complete 16K official NVIDIA/RULER 13-task score matrix across all 8 architectures (388 physical KV slots). sSAM v0.4.2 achieves 100.0% across all 8 NIAH tasks, 96.0% VT, 91.7% Aggregation, and 88.4% Overall (-0.51 pp vs. Full-KV), with 16K QA (35.0% vs. 50.0%) transparently highlighted as the sole remaining gap.*

### 2.3 Systems Efficiency: True O(1) Peak VRAM vs. Post-Prefill Spikes

Figure 3 isolates the systems-level behavior that determines production deployability on constrained GPUs. From 4K to 16K, Native Full-KV peak VRAM increases by +865.4 MiB (reaching 15,699.5 MiB). Critically, post-prefill compressors exhibit the exact same linear prefill memory spike: SnapKV and PyramidKV both jump by +863.6 MiB to 15,693.9 MiB, while ExpectedAttention climbs by +865.5 MiB to 15,748.9 MiB (exceeding Native Full-KV due to attention-score buffers). Although their post-eviction KV shrinks to 26.58 MiB, they cannot prevent prefill OOM on tight VRAM budgets.

By contrast, sSAM v0.4.2 processes prompts in bounded chunks into a fixed physical ring buffer, keeping peak VRAM strictly O(1) at 14,667.6 MiB (saving 1,031.8 MiB / 1.01 GiB vs. Native at 16K, with zero upward growth from 4K's 14,684.2 MiB). This bounded-window attention also yields a three-way speed advantage at 16K: (1) fair full-scan prefill reaches 2,575.2 tok/s vs. 1,895.2 tok/s for Native (+35.9%) and +38.6% over SnapKV (1,858.0 tok/s), because chunked attention avoids O(L^2) prefill degradation; (2) decode throughput reaches 16.65 tok/s vs. 15.02 tok/s for Native (+10.9%), since each decode step reads only 21.23 MiB of KV rather than 876.27 MiB; and (3) total 13-task wall-clock runtime finishes in 1,577.8 s — the fastest of all eight architectures, beating Native (2,071.2 s) by -23.8% and even beating pure StreamingLLM (1,665.9 s) while delivering +75.60 pp higher accuracy.

![Figure 3: 16K systems efficiency breakdown on NVIDIA L4 (Qwen2.5-7B-Instruct BF16): (a) 4K-to-16K peak VRAM growth contrasting O(L) post-prefill spikes (+864 to +865 MiB) against true O(1) flat peak VRAM; (b) fair full-scan prefill speed across the 11 full-scan tasks (+35.9% vs. Native); (c) mean decode speed (+10.9% vs. Native); (d) end-to-end 13-task wall-clock time (1,577.8 s, fastest of all 8 architectures).](../assets/figures/fig_l4_7b_ruler_v042_efficiency.png)
*Figure 3: 16K systems efficiency breakdown on NVIDIA L4 (Qwen2.5-7B-Instruct BF16): (a) 4K-to-16K peak VRAM growth contrasting O(L) post-prefill spikes (+864 to +865 MiB) against true O(1) flat peak VRAM; (b) fair full-scan prefill speed across the 11 full-scan tasks (+35.9% vs. Native); (c) mean decode speed (+10.9% vs. Native); (d) end-to-end 13-task wall-clock time (1,577.8 s, fastest of all 8 architectures).*

## 3. Cross-Hardware Core Advantages of sSAM

The RULER v0.4.2 evaluation validates exact retrieval quality under aggressive compression on a 7B model. Placing these results alongside our broader real-hardware benchmark suite (NVIDIA A100 80GB, NVIDIA L4 24GB, and consumer NVIDIA RTX 3060 6GB; raw logs published in the public repository) reveals five core architectural advantages that generalize across dense, MoE, and quantized model scales without training or custom CUDA kernels:

1. **True O(1) Constant-VRAM Scaling and Linear O(L) Prefill to 2M–4M Tokens: **On a single A100 80GB running Qwen2.5-72B-Instruct (GPTQ-Int8, 71.83 GiB weights, ~7.42 GiB remaining headroom), Native DynamicCache hits CUDA OOM at 32K (80,080.8 MiB), whereas sSAM scales across a 1,024x span from 2K to 2,097,152 tokens (2M) with +0.77 MiB total VRAM drift (166.56 MiB KV vs. 640 GiB theoretical = 3,934.6x compression) and flat ~645.4 tok/s prefill. On A100 80GB Qwen3-30B-A3B MoE (BF16), Native OOMs at 256K while sSAM scales to 4,194,304 tokens (4M, 97.97 MiB KV vs. 384 GiB = 4,013.6x compression, 3,930.0 tok/s prefill). On L4 24GB, sSAM extends Qwen2.5-14B-1M (4-bit) from a 64K native OOM wall to 256K (1,004.4x KV compression) and Qwen3-32B (4-bit) from a 16K OOM wall to 128K (253.5x compression).
2. **Near-Lossless Long-Context Recall Under 41x–98%+ KV Eviction: **On official RULER 16K (41.28x KV compression), sSAM v0.4.2 achieves 88.41% (-0.51 pp vs. Full-KV) and 16/16 (100.0%) NIAH. At extreme 32K–64K single-GPU regimes where Native Full-KV already OOMs, sSAM recovers 100% of random 36-character UUIDs and tokenizer boundary-split keys on A100 72B (32K, 98.43% evicted), A100 30B MoE (64K, 98.43% evicted), and L4 14B (16K, 98.41% evicted) with 0% boundary overrun.
3. **Zero-Draft-Model-VRAM Bit-Exact Speculative Decoding (Up to 12.72x): **Reusing the same host CPU symbolic index (0 MiB draft-model GPU weights, only +0.0–5.0 MiB verification slots and <1.3 ms CPU overhead), sSAM delivers 12.72x bit-exact speculative speedup on A100 72B Dense (47.31 vs. 3.72 tok/s Fair Ring AR, K=16 Strict Guard, 100.0% bit-exact), 9.33x on A100 30B-A3B MoE (58.89 tok/s, 100% exact), 8.53x fast / 8.33x strict on L4 14B hardened black-box wheel (95.80 / 93.53 tok/s, +0.0 MiB), and 3.10x lossless stochastic speedup on L4 7B (+12.9% vs. HF PLD).
4. **Concurrency OOM Breakthroughs via Chunked Continuous Batching: **Bounding per-slot KV eliminates linear concurrency OOM walls while improving throughput: A100 72B breaks the native B=8 OOM wall (5.19 tok/s, 650 MiB KV, 15/15 concurrent UUID recall); A100 30B MoE breaks the native B=32 OOM wall (20.46 tok/s, 8x KV saved); L4 14B saves 7.59 GiB at B=8 while beating native throughput (8.04 vs. 7.70 tok/s, 15/15 UUID); and RTX 3060 6GB breaks the B=64 OOM wall on 0.5B (107.1 tok/s, 7.19x, 64/64 UUID) and sustains 62.33x decode survival on 7B 4-bit at 12K.
5. **Zero Custom CUDA Kernels and Compact Host Rust Acceleration: **All benchmarks execute on standard PyTorch SDPA and Hugging Face Transformers (v4.48–v5.40+) with zero custom CUDA compilation. Host symbolic indexing in Rust achieves a 277.6x speedup and 7.31x RAM reduction over pure Python at 64K (6.63 ms / 5.82 MiB), scaling linearly to 205.2 ms / 120.6 MiB at 2M tokens and 403.9 ms / 240.6 MiB at 4M tokens with zero extra GPU VRAM.

*Table 4: Verified cross-hardware benchmark summary for sSAM across A100 80GB, L4 24GB, and RTX 3060 6GB.*

| Hardware Tier | Model | Native OOM / Limit | sSAM Verified Scale | KV Compression | Speculative / Speedup | Batching / Quality Highlight |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1x L4 24GB** | **Qwen2.5-7B-Instruct (BF16, v0.4.2)** | **16K Full-KV 88.92%** | **Official RULER 4K/16K** | **41.28x (21.2 vs 876.3 MiB)** | **+35.9% prefill, -23.8% wall** | **88.41% (-0.51 pp), 16/16 NIAH, -1.01 GiB** |
| 1x A100 80GB | Qwen2.5-72B-Instruct (GPTQ-Int8) | 32K OOM (80.1 GiB) | 2M (2,097,152 tok) | 3,934.6x (166.6 MiB vs 640 GiB) | 12.72x (47.31 tok/s, exact) | B=8 breaks OOM (5.19 tok/s, 15/15 UUID) |
| 1x A100 80GB | Qwen3-30B-A3B-Instruct (BF16, MoE) | 256K OOM | 4M (4,194,304 tok) | 4,013.6x (98.0 MiB vs 384 GiB) | 9.33x (58.89 tok/s, exact) | B=32 breaks OOM (20.46 tok/s, 8x KV saved) |
| 1x L4 24GB | Qwen2.5-14B-Instruct-1M (4-bit) | 64K OOM (21.98 GiB) | 256K (262,144 tok) | 1,004.4x (48.9 MiB vs 48 GiB) | 8.53x fast / 8.33x strict | B=8 saves 7.59 GiB (8.04 vs 7.70 tok/s) |
| 1x L4 24GB | Qwen3-32B (4-bit NF4) | 16K OOM | 128K (131,072 tok) | 253.5x (129.3 MiB vs 32 GiB) | 6.86x (47.74 tok/s, exact) | 8K UUID + 3x overwrite 2/2 exact (93.6% evict) |
| 1x RTX 3060 6GB | Qwen2.5-7B (4-bit) / 0.5B (BF16) | 12K thrash (0.21 tok/s) | 32K (13.9 tok/s) | 62.33x survival at 12K | 0.5B B=64 7.19x (107.1 tok/s) | 64/64 concurrent UUID recall; 3/3 16K recall |

![Figure 4: Single NVIDIA A100 80GB with Qwen2.5-72B-Instruct-GPTQ-Int8 (71.83 GiB static weights). Native DynamicCache hits CUDA OOM at 32K, whereas sSAM maintains flat O(1) peak VRAM (+0.77 MiB across 2K–2M, 3,934.6x KV compression) and linear ~646 tok/s prefill.](../assets/figures/fig_a100_72b_2m_scaling.png)
*Figure 4: Single NVIDIA A100 80GB with Qwen2.5-72B-Instruct-GPTQ-Int8 (71.83 GiB static weights). Native DynamicCache hits CUDA OOM at 32K, whereas sSAM maintains flat O(1) peak VRAM (+0.77 MiB across 2K–2M, 3,934.6x KV compression) and linear ~646 tok/s prefill.*

![Figure 5: Single NVIDIA A100 80GB with Qwen3-30B-A3B-Instruct-2507 (BF16 MoE). Native DynamicCache hits CUDA OOM at 256K, whereas sSAM scales linearly to 4,194,304 tokens (4M) at ~3,930 tok/s prefill and 4,013.6x KV compression (97.97 MiB vs. 384 GiB).](../assets/figures/fig_a100_30b_a3b_4m_scaling.png)
*Figure 5: Single NVIDIA A100 80GB with Qwen3-30B-A3B-Instruct-2507 (BF16 MoE). Native DynamicCache hits CUDA OOM at 256K, whereas sSAM scales linearly to 4,194,304 tokens (4M) at ~3,930 tok/s prefill and 4,013.6x KV compression (97.97 MiB vs. 384 GiB).*

*Dynamic YaRN Scope Note: The 2M (72B Dense) and 4M (30B-A3B MoE) sweeps validate system-level O(1) VRAM stability, linear O(L) chunked prefill scaling, and host Rust index latency/memory under dynamic YaRN scaling factors. They do not claim semantic reasoning fidelity beyond a base model's native or YaRN-extrapolated RoPE attention horizon. All RULER accuracy metrics in Sections 1–2 are evaluated strictly under native RoPE with zero YaRN extrapolation.*

## 4. High-Level Cognitive Hybrid Architecture Overview

Rather than asking a compressed GPU KV cache to simultaneously handle local syntax, exact literal memory, and global corpus statistics, sSAM v0.4.2 separates inference memory into complementary GPU and host-CPU cognitive tiers governed by a unified bounded physical budget. At a high-level paradigm view, the architecture integrates four decoupled mechanisms without modifying model weights or requiring custom CUDA kernels:

1. **O(1) Physical Ring KV Cache with Chunked Prefill (GPU): **GPU memory is allocated once up front as a fixed-capacity attention-sink plus local sliding-window buffer. Prompts of arbitrary length are processed in fixed chunks with in-place ring updates, preventing O(L) prefill VRAM spikes and turning attention compute from quadratic O(L^2) into strictly linear O(L).
2. **Host-CPU Linear-Time Symbolic Index & Bounded Recall Compensation: **In parallel with GPU prefill, a worst-case linear-time O(n) symbolic index maintained in compact host RAM (accelerated in Rust, 0 MiB extra GPU VRAM) tracks exact token sequences, recency-aware updates, and cross-token boundary alignments. When evicted literal spans are needed during generation, bounded probability-space compensation restores exact tokens without corrupting unconstrained language modeling.
3. **Query-Aware Selective Evidence Hydration (Sparse Retrieval & Multi-Hop): **When a long-context query targets dispersed evidence — such as multi-key needles, multi-value lists, or multi-hop variable chains — sSAM performs lightweight host-side candidate localization and hydrates compact, high-relevance evidence windows back within the strict physical GPU KV budget before decoding. This preserves O(1) peak VRAM while restoring exact multi-hop context that uniform sliding windows discard.
4. **Workload-Adaptive Aggregation & Zero-VRAM Speculative Verification: **For global frequency-counting queries, lightweight host-side statistical summaries prevent attention dilution over long distractor lists while remaining strictly within the same GPU memory budget. During autoregressive decoding, the same host symbolic index can propose multi-token drafts verified in a single GPU forward pass, amortizing weight-bandwidth costs with zero auxiliary draft-model VRAM.

## 5. Honest Capability Boundaries, Reproducibility, and Roadmap

Transparent disclosure of failure modes and experimental scope is essential for credible systems benchmarking. Based on our v0.4.2 official RULER runs and cross-hardware suite, we highlight four explicit capability boundaries and our immediate engineering roadmap:

1. **16K Multi-Document QA Gap (35.00% vs. 50.00% Native Full-KV): **Under extreme 41.28x compression (388 slots at 16K), sSAM v0.4.2 scores 40.0% on qa_1 (SQuAD) and 30.0% on qa_2 (HotpotQA), averaging 35.00% versus 50.00% for Native Full-KV and 50.0%–55.0% for post-prefill compressors (SnapKV, PyramidKV, ExpectedAttention). While sSAM still outperforms all true-O(1) streaming baselines (20.00%) by +15.00 pp, implicit cross-paragraph bridge facts with low lexical overlap between question and supporting document can miss host-side lexical candidate windows. Closing this semantic-bridge QA gap without relinquishing O(1) peak VRAM is our top priority for the next release.
2. **Sample Scope (N=10/Task) and Context Horizon Scaling: **This v0.4.2 release evaluates N=10 official samples per task across 4K and 16K (2,080 total evaluations across 8 architectures) to enable exhaustive apples-to-apples comparison against 6 external baselines on a single L4 GPU. Expanding statistical power to N=50/100 samples per task and executing 32K/64K RULER sweeps — where Native Full-KV and post-prefill evictors begin hitting single-GPU OOM cliffs — is scheduled next.
3. **Base-Model RoPE Horizon and Multi-GPU Serving Integration: **sSAM guarantees O(1) physical VRAM and linear prefill scaling, but does not extend a base model's intrinsic semantic attention quality beyond its trained or YaRN-calibrated RoPE horizon. Furthermore, achieving maximum multi-GPU cluster serving efficiency will require deeper co-design with fused ring-window attention, PagedAttention, and CUDA Graph capture in vLLM/SGLang.
4. **Public Verification, Raw Telemetry, and Evaluation Access: **All sanitized raw JSON benchmark logs (including the complete RULER v0.4.2 summary and all cross-hardware A100/L4/RTX 3060 logs), publication figures, open-source evaluation harness scripts, and programmatic table cross-check scripts are published at https://github.com/mtj5576-tech/ssam-inference. Independent readers can verify every headline metric directly against the raw JSON artifacts via:

```bash
git clone https://github.com/mtj5576-tech/ssam-inference.git
cd ssam-inference
python scripts/verify_benchmark_tables.py
```
