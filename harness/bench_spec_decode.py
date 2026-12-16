#!/usr/bin/env python3
"""Black-box fair Ring AR baseline vs zero-extra-VRAM speculative decoding K-Sweep.

Runs:
1. Isomorphic single-step autoregressive baseline on the exact same
   RingSinkWindowCache geometry (via public chunked_prefill,
   build_physical_causal_mask, and model_cache_kwargs).
2. Zero-extra-VRAM ssam.sam_generate speculative decoding across --k-list
   (e.g., 4,8,16), measuring speedup, acceptance statistics, and exact
   bit-for-bit token agreement against the isomorphic Ring AR baseline.

100% plaintext, offline-only (local_files_only=True), public API only.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ssam


DEFAULT_PROMPT = (
    "Below is a structured configuration specification for a distributed storage cluster.\n"
    "module storage_cluster_v2:\n"
    "  replication_factor: 3\n"
    "  heartbeat_interval_ms: 250\n"
    "  snapshot_retention_hours: 168\n"
    "  checksum_algorithm: sha256\n"
    "  compression_codec: zstd_level_3\n"
    "  wal_segment_size_mb: 64\n"
    "  compaction_threads: 8\n"
    "  read_quorum: 2\n"
    "  write_quorum: 2\n"
    "\n"
    "Repeat the exact configuration specification above for secondary cluster storage_cluster_v2:\n"
    "module storage_cluster_v2:\n"
)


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


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_vram(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))


def _run_fair_ring_ar(
    model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    sink_size: int,
    window_size: int,
    draft_capacity: int,
    chunk_size: int,
    eos_token_id: int | None,
    device: torch.device,
) -> Dict[str, Any]:
    """Single-step greedy AR on identical RingSinkWindowCache geometry."""
    _reset_vram(device)
    cache = ssam.RingSinkWindowCache(sink_size=sink_size, window_size=window_size, draft_capacity=draft_capacity)
    generated: List[int] = []

    _sync_device(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = ssam.chunked_prefill(model, input_ids, cache, chunk_size=chunk_size)
        last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        generated.append(next_tok)

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and next_tok == eos_token_id:
                break
            cur_pos = cache.get_seq_length()
            step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            mask = ssam.build_physical_causal_mask(
                cache=cache,
                batch_size=1,
                query_length=1,
                dtype=logits.dtype,
                device=device,
            )
            cache_kwargs = ssam.model_cache_kwargs(model, cache)
            out = model(
                input_ids=step_ids,
                attention_mask=mask,
                position_ids=pos_ids,
                use_cache=True,
                **cache_kwargs,
            )
            logits = out.logits
            next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)

    _sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    kv_mb = float(cache.memory_mb())
    peak_mb = _peak_vram_mb(device)

    return {
        "mode": "fair_ring_ar",
        "generated_ids": generated,
        "num_tokens": len(generated),
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(len(generated) / elapsed, 2),
        "kv_cache_mb": round(kv_mb, 3),
        "peak_vram_mb": round(peak_mb, 2),
    }


def _token_agreement(ref: List[int], cand: List[int]) -> Dict[str, Any]:
    n = min(len(ref), len(cand))
    if n == 0:
        return {"compared_tokens": 0, "matching_tokens": 0, "match_rate": 0.0, "bit_exact": False}
    matches = sum(1 for a, b in zip(ref[:n], cand[:n]) if a == b)
    bit_exact = (len(ref) == len(cand)) and (matches == n)
    return {
        "compared_tokens": n,
        "matching_tokens": matches,
        "match_rate": round(matches / float(n), 6),
        "bit_exact": bit_exact,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="sSAM black-box fair Ring AR vs speculative K-Sweep benchmark")
    parser.add_argument("--model-path", required=True, help="Local directory containing HuggingFace model weights")
    parser.add_argument(
        "--k-list",
        "--k-values",
        dest="k_list",
        default="4,8,16",
        help="Comma-separated max_draft_k values to sweep",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Number of tokens to generate")
    parser.add_argument("--sink-size", type=int, default=4, help="Attention sink token count")
    parser.add_argument("--window-size", type=int, default=256, help="Sliding ring window token count")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--strict-greedy", action="store_true", help="Enable bit-exact strict_greedy verification")
    parser.add_argument("--enable-memory", action="store_true", help="Enable memory injection during decode")
    parser.add_argument("--prompt-file", default=None, help="Optional UTF-8 text file to use as prompt")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model compute dtype",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--output", default="./results/spec_decode.json", help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    if not k_list:
        raise ValueError("--k-list must specify at least one positive integer")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    print(
        f"[INFO] sSAM version: {ssam.__version__} | device={device} | dtype={dtype} | "
        f"strict_greedy={args.strict_greedy}",
        flush=True,
    )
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

    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else DEFAULT_PROMPT
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    boundary_ids = ssam.boundary_token_ids_from_tokenizer(tokenizer, paragraph_only=False)

    max_dcap = max(k_list) + (1 if args.strict_greedy else 0)
    print("\n=== Phase 1: Fair Ring AR Baseline ===", flush=True)
    baseline = _run_fair_ring_ar(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        sink_size=args.sink_size,
        window_size=args.window_size,
        draft_capacity=max_dcap,
        chunk_size=args.chunk_size,
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )
    baseline_ids = baseline["generated_ids"]
    print(
        f"  Fair Ring AR | {baseline['tokens_per_sec']:>8.2f} tok/s | "
        f"tokens={baseline['num_tokens']} | kv={baseline['kv_cache_mb']:.3f} MB | "
        f"peak={baseline['peak_vram_mb']:.1f} MB",
        flush=True,
    )

    print("\n=== Phase 2: sSAM Speculative K-Sweep ===", flush=True)
    sweeps: List[Dict[str, Any]] = []
    for k in k_list:
        _reset_vram(device)
        cache = ssam.RingSinkWindowCache(
            sink_size=args.sink_size,
            window_size=args.window_size,
            draft_capacity=max_dcap,
        )
        cfg = ssam.SpeculativeConfig(
            max_draft_k=k,
            min_match_len=4,
            adaptive_k=True,
            do_sample=False,
            strict_greedy=args.strict_greedy,
            enable_memory=args.enable_memory,
            enable_boundary_heal=True,
            boundary_token_ids=boundary_ids,
            eos_token_id=tokenizer.eos_token_id,
        )
        res = ssam.sam_generate(
            model=model,
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            config=cfg,
            cache=cache,
            chunk_size=args.chunk_size,
            tokenizer=tokenizer,
        )
        gen_ids = (
            res.generated_ids[0].tolist()
            if isinstance(res.generated_ids, torch.Tensor) and res.generated_ids.dim() == 2
            else (res.generated_ids.tolist() if isinstance(res.generated_ids, torch.Tensor) else [int(x) for x in res.generated_ids])
        )
        agree = _token_agreement(baseline_ids, gen_ids)
        speedup = float(res.tokens_per_sec) / max(float(baseline["tokens_per_sec"]), 1e-9)

        entry = {
            "max_draft_k": k,
            "strict_greedy": args.strict_greedy,
            "enable_memory": args.enable_memory,
            "num_tokens": len(gen_ids),
            "elapsed_sec": round(float(res.elapsed_sec), 4),
            "tokens_per_sec": round(float(res.tokens_per_sec), 2),
            "speedup_vs_fair_ar": round(speedup, 3),
            "mean_accepted_tokens": round(float(res.mean_accepted_tokens), 3),
            "draft_trigger_rate": round(float(res.draft_trigger_rate), 4),
            "draft_acceptance_rate": round(float(res.draft_acceptance_rate), 4),
            "index_cpu_ms": round(float(res.index_cpu_ms), 3),
            "index_mem_kb": round(float(res.index_mem_kb), 2),
            "kv_cache_mb": round(float(res.kv_cache_mb), 3),
            "peak_vram_mb": round(float(res.peak_vram_mb), 2),
            "agreement_vs_fair_ar": agree,
        }
        sweeps.append(entry)
        print(
            f"  K={k:>2d} | {entry['tokens_per_sec']:>8.2f} tok/s ({entry['speedup_vs_fair_ar']:.2f}x) | "
            f"mean_acc={entry['mean_accepted_tokens']:.2f} | trig={entry['draft_trigger_rate']*100:.1f}% | "
            f"exact={agree['match_rate']*100:.2f}% (bit_exact={agree['bit_exact']})",
            flush=True,
        )

    baseline_summary = {k: v for k, v in baseline.items() if k != "generated_ids"}
    report = {
        "benchmark": "spec_decode",
        "ssam_version": ssam.__version__,
        "model_path": args.model_path,
        "device": str(device),
        "sink_size": args.sink_size,
        "window_size": args.window_size,
        "prompt_tokens": int(input_ids.shape[1]),
        "max_new_tokens": args.max_new_tokens,
        "baseline": baseline_summary,
        "k_sweep": sweeps,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass
    print(f"\n[DONE] Saved speculative decode report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
