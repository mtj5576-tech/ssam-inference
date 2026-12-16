# Offline Black-Box Verification & Public API Guide

External research labs and engineering teams can independently verify sSAM v0.2.1 on air-gapped infrastructure without inspecting proprietary source code or enabling outbound network access.

---

## 1. Audited Artifact Variants & Direct Downloads

All Round-2 hardened evaluation artifacts are published directly on [GitHub Release `v0.2.1`](https://github.com/mtj5576-tech/ssam-inference/releases/tag/v0.2.1), alongside open reproduction scripts in [`harness/`](../harness/) and a zero-Drive [Public Google Colab Notebook](../notebooks/sSAM_v0.2.1_Public_Blackbox_Repro_Colab.ipynb):

| Artifact | Purpose | Environment |
| :--- | :--- | :--- |
| `ssam-0.2.1-cp31{1,2,3}-cp31{1,2,3}-linux_x86_64.whl` | **GPU & CPU Benchmarking** (~818–891 KB) | Install directly via `pip install --no-deps` into an existing Linux CUDA PyTorch environment (Python 3.11 / 3.12 / 3.13) |
| `ssam-blackbox-eval-0.2.1-cpu.tar.gz` | **Air-Gapped Functional & Security Self-Check** (270 MB) | Flattened minimal-layer (2-layer OCI: rootfs + 32 B empty metadata layer) pure-UTC read-only CPU Docker image for zero-trust offline verification (Checks A–G). *Not for `--gpus all` LLM runs; use the wheels above on GPU hosts.* |
| `notebooks/sSAM_v0.2.1_Public_Blackbox_Repro_Colab.ipynb` | **Zero-Setup Cloud GPU Reproduction** | [Open in Google Colab](https://colab.research.google.com/github/mtj5576-tech/ssam-inference/blob/main/notebooks/sSAM_v0.2.1_Public_Blackbox_Repro_Colab.ipynb) on T4 15GB, L4 24GB, or A100 40/80GB with automatic SHA256 verification and open HF weights |
| `harness/*.py` | **Inspectable Evaluation Scripts** | `verify_blackbox_suite.py`, `bench_oom_scaling.py`, `bench_long_recall.py`, `bench_spec_decode.py`, `bench_continuous_batch.py` |

SHA256 digests for the latest Round-2 hardened release are published in [`artifacts/SHA256SUMS.txt`](../artifacts/SHA256SUMS.txt).

---

## 2. Three-Step Air-Gapped Verification Workflow

### Step 1: Verify Artifact Checksums

```bash
sha256sum -c SHA256SUMS.txt
```

### Step 2: Run the 7-Check Offline Self-Verification Suite (Zero-Trust Container)

Load the read-only CPU evaluation archive and execute the automated 7-check suite (Checks A–G: binary boundary & public API surface, constant-memory ring KV, Rust 64K index benchmark with independent wall-clock timing, >90% evicted recall & boundary-heal ablation, full-KV and Fair Ring AR bit-exact speculative decoding plus stochastic distribution consistency, `B=4` continuous batching 4/4 UUID recall, and end-to-end Hugging Face `model.generate()` parity) with **no network**, **read-only rootfs**, and **all Linux capabilities dropped**:

> **Note on Repository vs. Embedded Image Harness**: The v0.2.1 CPU image contains the original release snapshot of `verify_blackbox_suite.py`, whereas [`harness/verify_blackbox_suite.py`](../harness/verify_blackbox_suite.py) in this repository has been upgraded with additional external full-KV `DynamicCache` parity, independent wall-clock timing, and stochastic sampling checks (and omits legacy module checks). You can run the upgraded repository script inside the same read-only container by bind-mounting `-v $(pwd)/harness:/host_harness:ro` and running `python /host_harness/verify_blackbox_suite.py`.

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

# Exp 3a: Isomorphic Fair Ring AR vs Zero-Draft-Model-VRAM speculative K-sweep (fast greedy)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_spec_decode.py \
  --model-path ./models/target \
  --k-list 4,8,16 --max-new-tokens 96 \
  --output ./results/spec_decode_fast.json

# Exp 3b: Bit-exact strict_greedy verification mode
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_spec_decode.py \
  --model-path ./models/target \
  --k-list 4,8,16 --max-new-tokens 96 --strict-greedy \
  --output ./results/spec_decode_strict.json

# Exp 4: Chunked continuous batching (with native DynamicCache baseline) & concurrent UUID recall
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python harness/bench_continuous_batch.py \
  --model-path ./models/target \
  --batch-sizes 1,2,4,8 --context-len 4096 --window-size 256 \
  --output ./results/continuous_batch.json
```

### Step 4: Audit Published Tables Against Raw JSON Logs

All sanitized raw JSON run logs from the author's real-hardware benchmarks are published under [`results/raw/`](../results/raw/) with run metadata in [`results/manifest.json`](../results/manifest.json). Verify every headline number directly from the raw JSON logs:

```bash
python scripts/verify_benchmark_tables.py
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

## 4. Direct Download & Custom Enterprise Evaluation

- **Direct Public Download**: Download the audited Round-2 wheels (`cp311`/`cp312`/`cp313`), offline CPU Docker image, and `SHA256SUMS.txt` directly from [GitHub Release `v0.2.1`](https://github.com/mtj5576-tech/ssam-inference/releases/tag/v0.2.1), or launch the zero-setup [Google Colab Notebook](https://colab.research.google.com/github/mtj5576-tech/ssam-inference/blob/main/notebooks/sSAM_v0.2.1_Public_Blackbox_Repro_Colab.ipynb).
- **Custom ABI / Joint Benchmarks**: Email **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)**, or open a [Black-Box Evaluation Kit Request](../.github/ISSUE_TEMPLATE/blackbox_eval_request.yml) issue with your target GPU, Python ABI, and benchmark workload.
