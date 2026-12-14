# Offline Black-Box Verification & Public API Guide

External research labs and engineering teams can independently verify sSAM v0.2.1 on air-gapped infrastructure without inspecting proprietary source code or enabling outbound network access.

---

## 1. Audited Artifact Variants

Two complementary delivery artifacts are produced from the same audited build pipeline:

| Artifact | Purpose | Environment |
| :--- | :--- | :--- |
| `ssam-0.2.1-cp31{1,2,3}-cp31{1,2,3}-linux_x86_64.whl` | **GPU & CPU Benchmarking** (~818–891 KB) | Install directly via `pip install --no-deps` into an existing Linux CUDA PyTorch environment (Python 3.11 / 3.12 / 3.13) |
| `ssam-blackbox-eval-0.2.1-cpu.tar.gz` | **Air-Gapped Functional & Security Self-Check** (270 MB) | Single-layer pure-UTC read-only CPU Docker image for zero-trust offline verification (Checks A–G). *Not for `--gpus all` LLM runs; use the wheels above on GPU hosts.* |

SHA256 digests for the latest Round-2 hardened release are published in [`artifacts/SHA256SUMS.txt`](../artifacts/SHA256SUMS.txt).

---

## 2. Three-Step Air-Gapped Verification Workflow

### Step 1: Verify Artifact Checksums

```bash
sha256sum -c SHA256SUMS.txt
```

### Step 2: Run the 7-Check Offline Self-Verification Suite (Zero-Trust Container)

Load the read-only CPU evaluation archive and execute the automated 7-check suite (Checks A–G: binary boundary & public API surface, constant-memory ring KV, Rust 64K index benchmark, >90% evicted recall & boundary-heal ablation, bit-exact speculative decoding, `B=4` continuous batching 4/4 UUID recall, and end-to-end Hugging Face `model.generate()`) with **no network**, **read-only rootfs**, and **all Linux capabilities dropped**:

```bash
docker load -i ssam-blackbox-eval-0.2.1-cpu.tar.gz

docker run --rm \
  --network=none \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  ssam-blackbox-eval:0.2.1-cpu \
  python /eval/harness/verify_blackbox_suite.py
```

### Step 3: Run Full Offline GPU Benchmarks on Your Own Weights

On an air-gapped Linux GPU node with CUDA PyTorch and local model weights:

```bash
# Install the wheel matching your Python ABI (cp311 / cp312 / cp313)
pip install --no-deps ssam-0.2.1-cp312-cp312-linux_x86_64.whl

# Exp 1: Native OOM wall vs constant-VRAM linear prefill
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_oom_scaling.py \
  --model-path ./models/target \
  --lengths 4096,8192,16384,32768,65536,131072,262144 \
  --sink-size 4 --window-size 256 --chunk-size 512 \
  --output ./results/oom_scaling.json

# Exp 2: >98% evicted exact recall & boundary-heal ablation
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_long_recall.py \
  --model-path ./models/target \
  --context-len 16384 --sink-size 4 --window-size 256 \
  --output ./results/long_recall.json

# Exp 3: Isomorphic Fair Ring AR vs Zero-VRAM speculative K-sweep
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_spec_decode.py \
  --model-path ./models/target \
  --k-values 4,8,16 --max-new-tokens 96 \
  --output ./results/spec_decode.json

# Exp 4: Chunked continuous batching & concurrent UUID recall
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_continuous_batch.py \
  --model-path ./models/target \
  --batch-sizes 1,2,4,8 --prompt-len 4096 --window-size 256 \
  --output ./results/continuous_batch.json
```

---

## 3. Public Python API Surface (14 Exports)

The hardened wheel exposes strictly **14 public symbols** (plus `__version__`), backed by a complete `.pyi` type stub:

- **Physical Ring Cache & Prefill**: `RingSinkWindowCache`, `chunked_prefill`, `build_physical_causal_mask`, `model_cache_kwargs`, `cache_memory_mb`, `boundary_token_ids_from_tokenizer`
- **Zero-VRAM Speculative Decoding**: `SpeculativeConfig`, `SpeculativeResult`, `sam_generate`
- **Continuous Batching Engine**: `ContinuousBatchEngine`, `RequestResult`, `BatchRunResult`
- **Hugging Face Integration & Microbenchmark**: `make_hf_components`, `benchmark_index_overhead`

Minimal Hugging Face integration example:

```python
import ssam

cache, logits_processors = ssam.make_hf_components(
    sink_size=4,
    window_size=256,
    tokenizer=tokenizer,
    enable_memory=True,
    enable_boundary_heal=True,
)
output_ids = model.generate(
    input_ids,
    past_key_values=cache,
    logits_processor=logits_processors,
    max_new_tokens=64,
    do_sample=False,
)
```

---

## 4. How to Request an Evaluation Kit

To request the audited offline black-box evaluation wheels or CPU verification image:

1. Email **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)**, or open a [Black-Box Evaluation Kit Request](../.github/ISSUE_TEMPLATE/blackbox_eval_request.yml) issue.
2. Include your affiliation or research focus, target GPU model, Python version (`3.11`, `3.12`, or `3.13`), and models/workloads you plan to benchmark.
