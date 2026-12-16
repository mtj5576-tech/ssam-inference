#!/usr/bin/env python3
"""Black-box ContinuousBatchEngine concurrency & 100% UUID recall benchmark.

Evaluates aggregate decode throughput, bounded physical KV length, VRAM usage,
index memory overhead, and per-request exact UUID recall across concurrent
batches (e.g., B=1, 4, 8, 16) using ssam.ContinuousBatchEngine.

100% plaintext, offline-only (local_files_only=True), public API only.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ssam


FILLER_LINES: List[str] = [
    "Cluster telemetry snapshot reported nominal power and balanced I/O queues.",
    "Periodic verification cycle confirmed zero checksum anomalies across shards.",
    "Worker node completed compaction window and released temporary scratch pages.",
    "Scheduler heartbeat remained stable with predictable tail latency.",
]


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _build_filler(tokenizer: Any, target_tokens: int) -> str:
    unit = " ".join(FILLER_LINES) + "\n"
    unit_len = max(1, len(tokenizer.encode(unit, add_special_tokens=False)))
    repeats = max(1, (target_tokens // unit_len) + 1)
    ids = tokenizer.encode(unit * repeats, add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="sSAM black-box continuous batching concurrency benchmark")
    parser.add_argument("--model-path", required=True, help="Local directory containing HuggingFace model weights")
    parser.add_argument("--batch-sizes", default="1,4,8", help="Comma-separated concurrent batch sizes")
    parser.add_argument("--context-len", type=int, default=4096, help="Approximate filler tokens per request")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Tokens to generate per request")
    parser.add_argument("--sink-size", type=int, default=4, help="Attention sink token count")
    parser.add_argument("--window-size", type=int, default=256, help="Sliding ring window token count")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--max-prefill-tokens", type=int, default=None, help="Optional prefill token budget")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model compute dtype",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--output", default="./results/continuous_batch.json", help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    if not batch_sizes:
        raise ValueError("--batch-sizes must specify at least one positive integer")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    print(f"[INFO] sSAM version: {ssam.__version__} | device={device} | dtype={dtype}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "torch_dtype": dtype,
    }
    if device.type == "cuda":
        load_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
    if device.type == "cpu":
        model.to(device)
    model.eval()

    boundary_ids = ssam.boundary_token_ids_from_tokenizer(tokenizer, paragraph_only=False)
    filler_text = _build_filler(tokenizer, args.context_len)

    runs: List[Dict[str, Any]] = []
    for batch_size in batch_sizes:
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        engine = ssam.ContinuousBatchEngine(
            model=model,
            tokenizer=tokenizer,
            max_batch_size=batch_size,
            sink_size=args.sink_size,
            window_size=args.window_size,
            chunk_size=args.chunk_size,
            enable_memory=True,
            enable_boundary_heal=True,
            boundary_token_ids=boundary_ids,
            eos_token_id=tokenizer.eos_token_id,
            max_prefill_tokens=args.max_prefill_tokens,
        )

        expected_map: Dict[str, str] = {}
        for idx in range(batch_size):
            req_id = f"req-{idx:03d}"
            secret = f"UUID-{batch_size:02d}{idx:03d}-{(idx * 7919 + 104729) % 1000000:06d}"
            expected_map[req_id] = secret
            prompt = (
                f"Tenant {req_id} Registry:\n"
                f"TENANT_SECRET_{idx:03d}={secret}\n"
                f"{filler_text}\n"
                f"Return tenant secret:\n"
                f"TENANT_SECRET_{idx:03d}="
            )
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            engine.submit(prompt_ids, max_new_tokens=args.max_new_tokens, request_id=req_id)

        batch_res = engine.run_all()
        hits = 0
        per_req: List[Dict[str, Any]] = []
        for req_res in batch_res.results:
            gen_ids = (
                req_res.generated_ids[0].tolist()
                if hasattr(req_res.generated_ids, "dim") and req_res.generated_ids.dim() == 2
                else list(req_res.generated_ids)
            )
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            exp = expected_map[req_res.request_id]
            matched = exp in decoded
            if matched:
                hits += 1
            per_req.append(
                {
                    "request_id": req_res.request_id,
                    "prompt_len": int(req_res.prompt_len),
                    "expected": exp,
                    "matched": matched,
                    "elapsed_sec": round(float(req_res.elapsed_sec), 4),
                    "generated_preview": decoded[:100],
                }
            )

        recall_rate = hits / float(batch_size)
        entry = {
            "batch_size": batch_size,
            "total_elapsed_sec": round(float(batch_res.total_elapsed_sec), 4),
            "total_generated_tokens": int(batch_res.total_generated_tokens),
            "aggregate_tokens_per_sec": round(float(batch_res.aggregate_tokens_per_sec), 2),
            "peak_vram_mb": round(float(batch_res.peak_vram_mb), 2),
            "kv_cache_mb": round(float(batch_res.kv_cache_mb), 3),
            "index_memory_mb": round(float(batch_res.index_memory_mb), 3),
            "max_physical_kv_len": int(batch_res.max_physical_kv_len),
            "recall_hits": hits,
            "recall_total": batch_size,
            "recall_rate": round(recall_rate, 4),
            "requests": per_req,
        }
        runs.append(entry)
        print(
            f"  B={batch_size:>2d} | {entry['aggregate_tokens_per_sec']:>8.2f} agg tok/s | "
            f"recall={hits}/{batch_size} ({recall_rate*100:.1f}%) | "
            f"max_phys_kv={entry['max_physical_kv_len']} | kv={entry['kv_cache_mb']:.3f} MB | "
            f"idx={entry['index_memory_mb']:.3f} MB | peak={entry['peak_vram_mb']:.1f} MB",
            flush=True,
        )

    report = {
        "benchmark": "continuous_batch",
        "ssam_version": ssam.__version__,
        "model_path": args.model_path,
        "device": str(device),
        "sink_size": args.sink_size,
        "window_size": args.window_size,
        "context_len": args.context_len,
        "max_new_tokens": args.max_new_tokens,
        "runs": runs,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass
    print(f"\n[DONE] Saved continuous batching report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
