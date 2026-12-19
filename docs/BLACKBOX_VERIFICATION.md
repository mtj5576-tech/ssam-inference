# Offline Black-Box Verification & Public API Guide

External research labs and engineering teams can independently verify sSAM v0.2.1 on air-gapped infrastructure without inspecting proprietary source code or enabling outbound network access.

---

## 1. Evaluation Access Update — External API Opening Soon for Testing

> **Notice / 开放公告**: An **external OpenAI-compatible API endpoint** backed by **sSAM v0.4.2+** will be **opened soon for external testing** (近期将开放外部 API 测试接口，支持 OpenAI 兼容协议，供外部研究者与工程团队直接在线实测长上下文与高压缩推理表现). Public GitHub Release `v0.2.1` black-box binary downloads (`cp311`/`cp312`/`cp313` wheels, the offline CPU Docker archive, and the release-linked Colab notebook) have been retired to provide zero-setup API testing while keeping proprietary inference binaries server-side. Reach out at **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)** or open an evaluation request issue to reserve early testing access.

The open-source evaluation harness scripts ([`harness/`](../harness/)), sanitized raw JSON benchmark logs ([`results/raw/`](../results/raw/)), and table audit script ([`scripts/verify_benchmark_tables.py`](../scripts/verify_benchmark_tables.py)) remain publicly inspectable in this repository:

| Resource | Status | Purpose |
| :--- | :---: | :--- |
| **External Testing API Endpoint (OpenAI-Compatible)** | Opening Soon (近期开放) | Zero-setup external API endpoint for live testing of sSAM v0.4.2+; email or open an issue to request early access |
| `harness/*.py` | Public | Inspectable evaluation scripts (`verify_blackbox_suite.py`, `bench_oom_scaling.py`, `bench_long_recall.py`, `bench_spec_decode.py`, `bench_continuous_batch.py`) |
| `results/raw/` + `scripts/verify_benchmark_tables.py` | Public | Sanitized raw JSON run logs and automated verification script for all published benchmark tables |
| `v0.2.1` public wheels, CPU Docker archive & Colab notebook | Retired | Public binary downloads removed; historical SHA256 record archived in [`artifacts/SHA256SUMS.txt`](../artifacts/SHA256SUMS.txt) |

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

## 4. Requesting Hosted API Access & Joint Benchmarks

- **Invite-Only Hosted API Preview**: Public v0.2.1 black-box binary downloads have been retired. Email **[mtj5576@gmail.com](mailto:mtj5576@gmail.com)** or open an [Evaluation Request](../.github/ISSUE_TEMPLATE/blackbox_eval_request.yml) issue with your target context length and benchmark workload to request early API access.
