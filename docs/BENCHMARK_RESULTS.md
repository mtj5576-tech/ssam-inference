# Complete Cross-Hardware Benchmark Results (sSAM v0.2.1)

All metrics in this document are verified directly against the sanitized raw JSON benchmark logs published in [`results/raw/`](../results/raw/) (with run metadata in [`results/manifest.json`](../results/manifest.json)) collected on real GPUs across three hardware tiers: **NVIDIA A100-SXM4-80GB**, **NVIDIA L4 24GB**, and **NVIDIA GeForce RTX 3060 6GB**. Run `python scripts/verify_benchmark_tables.py` to programmatically cross-check headline figures against the raw JSON logs.

---

## 1. Single NVIDIA A100 80GB — Dense 72B (`Qwen2.5-72B-Instruct-GPTQ-Int8`)

**Hardware & Stack**: NVIDIA A100-SXM4-80GB (`79.25 GiB` usable), PyTorch `2.14.1+cu130`, CUDA `13.0`, Transformers `5.24.1`, sSAM `v0.2.1` (Rust native backend).  
**Model Profile**: 80 layers, 8 KV heads, `head_dim=128`, `320.0 MiB` FP16 KV per 1K tokens, static weights `73,555.42 MiB` (`71.83 GiB`), remaining VRAM headroom `~7.42 GiB`. Ring geometry: `4+512` (physical KV length 533, `166.56 MiB`), `chunk=256`.

### 1.1 Memory Scaling & Linear Prefill (2K -> 2M)

| Context Length | RoPE / YaRN | Native `DynamicCache` Peak VRAM | Native Prefill (`tok/s`) | Native Decode (`tok/s`) | sSAM Peak VRAM (MiB) | sSAM KV (MiB) | KV Compression | sSAM Prefill (`tok/s`) | sSAM Decode (`tok/s`) | Rust Index CPU / RAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2,048 | native | 74,742.18 MiB | 206.21 | 3.64 | 74,268.44 | 166.56 | 3.8x | 653.33 | 3.71 | — |
| 4,096 | native | 75,382.70 MiB | 621.79 | 3.69 | 74,268.45 | 166.56 | 7.7x | 651.37 | 3.71 | — |
| 8,192 | native | 76,663.73 MiB | 569.53 | 3.65 | 74,268.48 | 166.56 | 15.4x | 650.12 | 3.71 | — |
| 16,384 | native | 79,227.79 MiB | 490.13 | 3.56 | 74,268.55 | 166.56 | 30.7x | 648.75 | 3.72 | — |
| 32,768 | YaRN 2x | **CUDA OOM** (80,080.79) | OOM | OOM | 74,268.67 | 166.56 | 61.5x | 647.78 | 3.71 | — |
| 65,536 | YaRN 4x | — | — | — | 74,268.92 | 166.56 | 123.0x | 646.90 | 3.71 | 20.33 ms / 4.31 MiB |
| 131,072 | YaRN 8x | — | — | — | 74,269.42 | 166.56 | 245.9x | 646.51 | 3.69 | 28.33 ms / 8.06 MiB |
| 262,144 | YaRN 16x | — | — | — | 74,270.42 | 166.56 | 491.8x | 646.49 | 3.71 | 54.21 ms / 15.56 MiB |
| 524,288 | YaRN 32x | — | — | — | 74,269.21 | 166.56 | 983.7x | 646.84 | 3.70 | 47.21 ms / 30.56 MiB |
| 1,048,576 (1M) | YaRN 64x | — | — | — | 74,269.21 | 166.56 | 1,967.3x | 646.46 | 3.71 | 89.96 ms / 60.56 MiB |
| 2,097,152 (2M) | YaRN 128x | — | — | — | **74,269.21** | **166.56** | **3,934.6x** | **645.44** | **3.71** | **205.16 ms / 120.56 MiB** |

### 1.2 Full Speculative Decoding K-Sweep (`Qwen2.5-72B-Instruct-GPTQ-Int8`)

| Task (Tokens) | Mode | Throughput (`tok/s`) | Speedup vs Fair AR | MAT | Bit-Exact vs AR | Fallbacks | Extra KV Slot | CPU Index Overhead |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `citation_qa` (96) | Fair Ring AR | 3.72 | 1.00x | 1.00 | Baseline | — | 0.00 MiB | — |
| `citation_qa` (96) | K=4 Greedy / Strict Guard | 17.21 / 13.81 | 4.63x / 3.71x | 5.00 / 3.96 | 100.0% / 100.0% | — / 0 | +1.25 MiB | 1.23 ms |
| `citation_qa` (96) | K=8 Greedy / Strict Guard | 28.29 / 26.17 | 7.61x / 7.03x | 8.64 / 7.92 | 100.0% / 100.0% | — / 0 | +2.50 MiB | 0.78 ms |
| `citation_qa` (96) | K=16 Greedy / Strict Guard | **47.23 / 47.31** | **12.70x / 12.72x** | **15.83 / 15.83** | **100.0% / 100.0%** | — / 0 | +5.00 MiB | 0.81 / 0.61 ms |
| `code_completion` (73) | Fair Ring AR | 3.72 | 1.00x | 1.00 | Baseline | — | 0.00 MiB | — |
| `code_completion` (73) | K=4 Greedy / Strict Guard | 6.21 / 5.45 | 1.67x / 1.47x | 1.70 / 1.48 | 1.37% / 61.64% | — / 1 | +1.25 MiB | — |
| `code_completion` (73) | K=8 Greedy / Strict Guard | 6.19 / 5.62 | 1.66x / 1.51x | 1.70 / 1.53 | 1.37% / 61.64% | — / 1 | +2.50 MiB | — |
| `code_completion` (73) | K=16 Greedy / Strict Guard | 6.53 / 5.91 | 1.76x / 1.59x | 1.79 / 1.61 | 1.37% / 61.64% | — / 1 | +5.00 MiB | — |
| `natural_text` (96) | Fair Ring AR | 3.71 | 1.00x | 1.00 | Baseline | — | 0.00 MiB | — |
| `natural_text` (96) | K=4 Greedy / Strict Guard | 4.87 / 4.80 | 1.31x / 1.30x | — / 1.30 | 100.0% / 100.0% | — / 0 | +1.25 MiB | — |
| `natural_text` (96) | K=8 Greedy / Strict Guard | 4.94 / 4.94 | 1.33x / 1.33x | — / 1.34 | 100.0% / 100.0% | — / 0 | +2.50 MiB | — |
| `natural_text` (96) | K=16 Greedy / Strict Guard | **5.01 / 5.02** | **1.35x / 1.35x** | — / 1.36 | **100.0% / 100.0%** | — / 0 | +5.00 MiB | — |

### 1.3 Continuous Batching (`L=4096`, `W=256`, Max Physical KV 260)

| Batch Size | Native KV (MiB) | Native Peak VRAM (MiB) | Native Throughput (`tok/s`) | sSAM KV (MiB) | sSAM Peak VRAM (MiB) | sSAM Throughput (`tok/s`) | Rust SAM RAM | UUID Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B=1 | 1,287.19 | 75,456.95 | 1.88 | 81.25 | 74,272.16 | 1.89 | 0.30 MiB | 1/1 (100%) |
| B=2 | 2,574.38 | 76,885.35 | 2.97 | 162.50 | 74,516.78 | 3.08 | 0.60 MiB | 2/2 (100%) |
| B=4 | 5,148.75 | 79,742.17 | 4.15 | 325.00 | 74,681.02 | 4.42 | 1.20 MiB | 4/4 (100%) |
| B=8 | OOM | 80,007.29 (OOM) | OOM | **650.00** | **75,658.34** | **5.19** | **2.41 MiB** | **8/8 (100%)** |

---

## 2. Single NVIDIA A100 80GB — Sparse MoE 4M (`Qwen3-30B-A3B-Instruct-2507`, BF16)

**Model Profile**: Pure BF16 static weights `58,296.43 MiB` (`56.93 GiB`), `96.0 MiB` KV per 1K tokens, ring `4+1024`, `chunk=1024`.

| Metric | Native `DynamicCache` | sSAM v0.2.1 | Key Delta |
| :--- | :---: | :---: | :--- |
| **OOM Wall / Max Context** | 128K (`73,055.9 MiB`), **256K OOM** | **4,194,304 (4M)** (`58,632.6 MiB`) | `+32.05 MiB` drift across 2K->4M; **4,013.6x** KV compression (`97.97 MiB` vs 384 GiB) |
| **Prefill Throughput** | 128K drops to `931.51 tok/s` | 128K `4,137.00` / 1M `4,095.77` / 4M `3,929.96 tok/s` | **4.44x** faster at 128K; 1M in 4.27 min, 4M in 17.79 min |
| **Rust Engine vs Pure Python (64K)** | `1,840.41 ms` / `42.49 MiB` (Python) | `6.63 ms` / `5.82 MiB` (Rust) | **277.61x faster**, **7.31x** lower host RAM (`4M`: `403.88 ms / 240.56 MiB`) |
| **64K Recall (98.43% Evicted)** | UUID 0%, 9-tok Heal OFF 0% | UUID **100%**, 9-tok Heal ON **100%** | 0% boundary overrun |
| **Speculative K=16 (`citation_qa`)** | Fair Ring AR `6.31 tok/s` | Greedy `58.89` (**9.33x**) / Guard `57.44` (**9.10x**) | MAT `15.83`, **100.0% bit-exact**, `+0.03 MiB`, `0.78 ms` CPU |
| **Speculative (`code` / `natural`)** | Fair Ring AR `6.39 / 6.38 tok/s` | Code Guard K=16 `11.50` (**1.80x**) / Nat K=8 `7.93` (**1.24x**) | **100.0% bit-exact** (code Guard 1 fallback) |
| **Continuous Batching (`L=4096, W=512`)** | B=16 `74,009.9 MiB`, **B=32 OOM** | **B=32** `20.46 tok/s` (`60,453.4 MiB`, KV `1,548 MiB`) | **4.33x** scaling vs B=1 (`4.72 tok/s`), 32-tenant Rust RAM `9.63 MiB` |

---

## 3. Single NVIDIA L4 24GB (`22.03 GiB` Usable)

### 3.1 Hardened Black-Box Wheel Verification (`Qwen2.5-14B-Instruct-1M-bnb-4bit`, `cp313`)

Measured strictly via the compiled 2-binary hardened black-box wheel (2 stripped native extensions, 0 source files, 14 public APIs; `sink=4`, `window=256`, `chunk=512`; base weights `9,472.28 MiB`):

| Context Length | Native Peak VRAM (MiB) | Native Prefill / Decode (`tok/s`) | sSAM Peak VRAM (MiB) | sSAM KV (MiB) | KV Compression | sSAM Prefill / Decode (`tok/s`) | Rust Index CPU / RAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4,096 | 10,441.12 | 802.11 / 10.99 | 9,720.44 | 48.94 | 15.7x | 1,009.17 / 11.51 | 0.61 ms / 0.43 MiB |
| 16,384 | 12,921.78 | 756.94 / 11.53 | 9,720.53 | 48.94 | 62.8x | 993.12 / 11.41 | 2.67 ms / 1.91 MiB |
| 49,152 (48K) | 19,754.03 | 434.65 / 6.09 | — | — | — | — | — |
| 65,536 (64K) | **CUDA OOM** (21,915.91) | OOM | 9,720.91 | 48.94 | 251.1x | 1,014.63 / 11.64 | 18.61 ms / 8.84 MiB |
| 131,072 (128K) | — | — | 9,721.70 | 48.94 | 502.2x | 988.84 / 11.47 | 47.08 ms / 15.99 MiB |
| 262,144 (256K) | — | — | **9,722.70** | **48.94** | **1,004.4x** | **1,004.69 / 11.50** | **99.34 ms / 30.46 MiB** |

- **16K Recall (98.41% Evicted)**: UUID exact recall (`OFF=0% -> ON=100%`), long-key tokenizer boundary heal (`OFF=0% -> ON=100%`), 5-token short-key boundary heal (`OFF=0% -> ON=100%`), all 0% overrun. *(Boundary note: 4-bit 3x overwrite returned the earlier assignment under this prompt layout.)*
- **Speculative K-Sweep (+0.0 MiB Extra VRAM)**: `citation_qa` K=16 **`95.80 tok/s` (`8.53x` fast)** / **`93.53 tok/s` (`8.33x` strict)** (100% bit-exact, MAT `13.57`, acceptance `98.88%`); `code_completion` K=16 **`55.30 tok/s` (`4.93x` strict)** (100% bit-exact, MAT `5.94`); `natural_text` `1.13x–1.17x` zero slowdown (`K=16 strict` 100% bit-exact).
- **Continuous Batching (`L=4096, W=256, B=1..8`)**: `B=8` compresses KV `15.86x` (`390.0` vs `6,184.5 MiB`), saves **`7.59 GiB`** total VRAM (`10,265.0` vs `18,040.7 MiB`), leads throughput **`8.04 vs 7.70 tok/s` (+4.4%)**, and achieves **15/15 (100%)** concurrent UUID recall (`7.33 MiB` host index RAM).

### 3.2 Additional L4 24GB Benchmarks (Technical Report v0.2)

- **`Qwen3-32B-bnb-4bit`** (weights `17.89 GiB`, `256 MiB/1K` KV, ring `4+512`): Native hits **CUDA OOM at 16K**; sSAM runs to **128K** (`129.25 MiB` KV = **253.5x** compression, peak VRAM `18,940.8 -> 18,945.3 MiB`, prefill `362.2 tok/s`, decode `7.37 tok/s`), achieves **2/2 exact** on 8K UUID + 3x overwrite (93.6% evicted), and delivers **`6.86x`** (`47.74 tok/s`, 100% bit-exact) speculative speedup on `citation_qa`.
- **`Qwen2.5-7B` (BF16)**: At 16K, KV compresses **62.77x** (`896.0 -> 14.27 MiB`), peak VRAM stays locked (`14,661.2 -> 14,661.3 MiB`, saving `1.06 GiB`), decode beats full KV by **+13.3%** (`16.72 vs 14.76 tok/s`), WikiText-2 16K PPL shifts by only **+1.38%** (`5.40 -> 5.47`), and lossless stochastic speculative sampling (`3.10x`, `50.34 tok/s`) outperforms Hugging Face PLD (`2.75x`, `44.59 tok/s`) by **+12.9%**.

---

## 4. Consumer GPU — NVIDIA RTX 3060 6GB

- **`Qwen2.5-7B-bnb-4bit` (2K -> 32K)**: Native thrashes to `4.77–6.35 tok/s` at 8K, collapses to **`0.21 tok/s`** at 12K, and cannot run 16K–32K; sSAM locks VRAM at `4,463–4,464 MiB`, sustains **`13.09 tok/s` at 12K (62.33x survival speedup)** and **`13.4–13.9 tok/s` at 32K**, and passes **3/3 exact recall** (citation, UUID, 3x overwrite) at 16K with 0% overrun.
- **`Qwen2.5-0.5B` (BF16) Continuous Batching (`L≈3,116`, `W=256`, `B=1..64`)**: Native thrashes at `B=32` (`38.5–39.3 tok/s`) and OOMs at `B=64`; sSAM v0.2.1 outperforms native across `B=8/16/32` by `+24.8%` to `2.66x` (`69.0 / 89.3 / 102.6 tok/s`), reaches **`107.1 tok/s` at `B=64` (7.19x, peak `1,856.3 MiB`)**, and achieves **64/64 (100%)** concurrent UUID recall.
