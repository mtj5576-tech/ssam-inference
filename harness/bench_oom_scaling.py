#!/usr/bin/env python3
"""Black-box VRAM scaling and linear prefill benchmark for sSAM.

Compares native HuggingFace DynamicCache (until OOM) against
ssam.RingSinkWindowCache + ssam.chunked_prefill on local model weights,
and records Rust index overhead via ssam.benchmark_index_overhead.

100% plaintext, offline-only (local_files_only=True), public API only.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import ssam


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


def _reset_vram_stats(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))


def _save_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass


def _get_rotary_module(model: Any) -> Optional[Any]:
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        return None
    return getattr(base, "rotary_emb", None)


def _snapshot_native_rope(model: Any) -> Dict[str, Any]:
    """Capture original RoPE configuration once before any per-length sweep."""
    cfg = model.config
    native_max = int(getattr(cfg, "max_position_embeddings", 32768))
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        native_theta = float(rope_params["rope_theta"])
    else:
        native_theta = float(getattr(cfg, "rope_theta", 10000.0))
    return {
        "native_max_position_embeddings": native_max,
        "native_rope_theta": native_theta,
        "native_rope_scaling": copy.deepcopy(getattr(cfg, "rope_scaling", None)),
        "native_rope_parameters": copy.deepcopy(rope_params) if isinstance(rope_params, dict) else None,
        "active_mode": "native",
        "active_max_pos": native_max,
        "active_factor": 1.0,
    }


def _rebuild_rotary_emb_inplace(model: Any) -> Dict[str, Any]:
    """Re-instantiate base.rotary_emb from model.config so inv_freq, rope_type, and attention_scaling truly update."""
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None or not hasattr(base, "rotary_emb"):
        return {"rope_type": "unknown", "attention_scaling": None}
    rotary_cls = type(base.rotary_emb)
    dev = next(model.parameters()).device
    try:
        new_rotary = rotary_cls(config=model.config, device=dev)
    except TypeError:
        new_rotary = rotary_cls(config=model.config)
    base.rotary_emb = new_rotary.to(dev)
    actual_type = str(getattr(base.rotary_emb, "rope_type", "unknown"))
    actual_scale = getattr(base.rotary_emb, "attention_scaling", None)
    return {
        "rope_type": actual_type,
        "attention_scaling": round(float(actual_scale), 6) if actual_scale is not None else None,
    }


def _inspect_rotary_state(model: Any, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    rotary = _get_rotary_module(model)
    actual_type = str(getattr(rotary, "rope_type", "unknown")) if rotary is not None else "unknown"
    actual_scale = getattr(rotary, "attention_scaling", None) if rotary is not None else None
    return {
        "rope_mode": snapshot["active_mode"],
        "rope_type": actual_type,
        "rope_factor": float(snapshot["active_factor"]),
        "max_position_embeddings": int(getattr(model.config, "max_position_embeddings", snapshot["active_max_pos"])),
        "attention_scaling": round(float(actual_scale), 6) if actual_scale is not None else None,
    }


def restore_native_rope_inplace(model: Any, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Restore original model RoPE configuration and rebuild rotary_emb in-place."""
    if snapshot.get("active_mode") == "native":
        return _inspect_rotary_state(model, snapshot)
    cfg = model.config
    native_max = int(snapshot["native_max_position_embeddings"])
    cfg.max_position_embeddings = native_max
    if snapshot.get("native_rope_parameters") is not None and hasattr(cfg, "rope_parameters"):
        cfg.rope_parameters = copy.deepcopy(snapshot["native_rope_parameters"])
    elif hasattr(cfg, "rope_scaling"):
        cfg.rope_scaling = copy.deepcopy(snapshot["native_rope_scaling"])
    _rebuild_rotary_emb_inplace(model)
    snapshot.update({"active_mode": "native", "active_max_pos": native_max, "active_factor": 1.0})
    return _inspect_rotary_state(model, snapshot)


def ensure_rope_capacity_inplace(model: Any, snapshot: Dict[str, Any], target_seq_len: int) -> Dict[str, Any]:
    """Configure and rebuild rotary_emb per sequence length so native lengths remain untouched."""
    native_max = int(snapshot["native_max_position_embeddings"])
    if target_seq_len <= native_max:
        return restore_native_rope_inplace(model, snapshot)

    ratio = float(target_seq_len) / float(max(native_max, 1))
    pow2_factor = float(2 ** math.ceil(math.log2(max(1.0, ratio))))
    new_max_pos = int(native_max * pow2_factor)
    if snapshot["active_mode"] != "native" and int(snapshot["active_max_pos"]) == new_max_pos:
        return _inspect_rotary_state(model, snapshot)

    native_theta = float(snapshot["native_rope_theta"])
    yarn_params = {
        "rope_type": "yarn",
        "rope_theta": native_theta,
        "factor": pow2_factor,
        "original_max_position_embeddings": native_max,
    }
    cfg = model.config
    cfg.max_position_embeddings = new_max_pos
    if hasattr(cfg, "rope_parameters") and isinstance(getattr(cfg, "rope_parameters", None), dict):
        updated_params = copy.deepcopy(snapshot["native_rope_parameters"] or dict(cfg.rope_parameters))
        updated_params.update(yarn_params)
        cfg.rope_parameters = updated_params
    elif hasattr(cfg, "rope_scaling"):
        cfg.rope_scaling = {
            "rope_type": "yarn",
            "factor": pow2_factor,
            "original_max_position_embeddings": native_max,
        }

    rebuilt = _rebuild_rotary_emb_inplace(model)
    snapshot.update(
        {
            "active_mode": f"yarn_{pow2_factor:.1f}x",
            "active_max_pos": new_max_pos,
            "active_factor": pow2_factor,
        }
    )
    state = _inspect_rotary_state(model, snapshot)
    state.update(rebuilt)
    return state


def _make_synthetic_input_ids(tokenizer: Any, seq_len: int, device: torch.device) -> torch.Tensor:
    vocab_size = int(getattr(tokenizer, "vocab_size", 32000))
    low = min(100, max(1, vocab_size - 2))
    high = max(low + 1, min(vocab_size - 1, low + 4096))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026 + seq_len)
    ids = torch.randint(low, high, (1, seq_len), generator=gen, dtype=torch.long)
    return ids.to(device)


def _measure_baseline_dynamic_cache(
    model: Any,
    input_ids: torch.Tensor,
    chunk_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    _reset_vram_stats(device)
    try:
        cache = DynamicCache()
        _sync_device(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, seq_len, chunk_size):
                chunk = input_ids[:, start : start + chunk_size]
                out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
        _sync_device(device)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        kv_mb = float(ssam.cache_memory_mb(cache))
        peak_mb = _peak_vram_mb(device)
        del cache
        _reset_vram_stats(device)
        return {
            "seq_len": seq_len,
            "status": "ok",
            "oom": False,
            "elapsed_sec": round(elapsed, 4),
            "prefill_tok_per_sec": round(seq_len / elapsed, 2),
            "kv_cache_mb": round(kv_mb, 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg.lower()
        peak_mb = _peak_vram_mb(device)
        _reset_vram_stats(device)
        if not is_oom:
            raise
        return {
            "seq_len": seq_len,
            "status": "oom",
            "oom": True,
            "peak_vram_mb": round(peak_mb, 2),
            "error": msg.splitlines()[0][:240],
        }


def _measure_ssam_prefill(
    model: Any,
    input_ids: torch.Tensor,
    sink_size: int,
    window_size: int,
    chunk_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    _reset_vram_stats(device)
    cache = ssam.RingSinkWindowCache(sink_size=sink_size, window_size=window_size, draft_capacity=0)
    _sync_device(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = ssam.chunked_prefill(model, input_ids, cache, chunk_size=chunk_size)
    _sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    phys_len = int(cache.physical_seq_length())
    logical_len = int(cache.get_seq_length())
    kv_mb = float(cache.memory_mb())
    peak_mb = _peak_vram_mb(device)
    idx_ms, idx_mib = ssam.benchmark_index_overhead(seq_len)

    cache.reset()
    del cache
    _reset_vram_stats(device)

    return {
        "seq_len": seq_len,
        "status": "ok",
        "elapsed_sec": round(elapsed, 4),
        "prefill_tok_per_sec": round(seq_len / elapsed, 2),
        "logical_kv_len": logical_len,
        "physical_kv_len": phys_len,
        "kv_cache_mb": round(kv_mb, 3),
        "peak_vram_mb": round(peak_mb, 2),
        "index_cpu_ms": round(float(idx_ms), 3),
        "index_heap_mib": round(float(idx_mib), 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="sSAM black-box VRAM scaling & linear prefill benchmark")
    parser.add_argument("--model-path", required=True, help="Local directory containing HuggingFace model weights")
    parser.add_argument(
        "--lengths",
        default="4096,8192,16384,32768,65536",
        help="Comma-separated sequence lengths to benchmark",
    )
    parser.add_argument("--sink-size", type=int, default=4, help="Attention sink token count")
    parser.add_argument("--window-size", type=int, default=256, help="Sliding ring window token count")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model compute dtype",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip native DynamicCache baseline sweep")
    parser.add_argument(
        "--max-baseline-len",
        type=int,
        default=None,
        help="Optional maximum sequence length for DynamicCache baseline",
    )
    parser.add_argument("--output", default="./results/oom_scaling.json", help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if not lengths:
        raise ValueError("--lengths must specify at least one positive integer")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    print(f"[INFO] sSAM version: {ssam.__version__} | device={device} | dtype={dtype}", flush=True)
    print(f"[INFO] Loading local model from: {args.model_path}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    load_kwargs: Dict[str, Any] = {
        "local_files_only": True,
        "low_cpu_mem_usage": True,
    }
    _fp_sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    if "dtype" in _fp_sig.parameters:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    if device.type == "cuda":
        load_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kwargs)
    if device.type == "cpu":
        model.to(device)
    model.eval()

    rope_snapshot = _snapshot_native_rope(model)
    report: Dict[str, Any] = {
        "benchmark": "oom_scaling",
        "ssam_version": ssam.__version__,
        "model_path": args.model_path,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "native_max_position_embeddings": rope_snapshot["native_max_position_embeddings"],
        "native_rope_theta": rope_snapshot["native_rope_theta"],
        "sink_size": args.sink_size,
        "window_size": args.window_size,
        "chunk_size": args.chunk_size,
        "lengths": lengths,
        "baseline_dynamic_cache": [],
        "ssam_ring_cache": [],
    }
    out_path = Path(args.output)

    try:
        if not args.skip_baseline:
            print("\n=== Phase 1: Native DynamicCache Baseline ===", flush=True)
            for seq_len in lengths:
                if args.max_baseline_len is not None and seq_len > args.max_baseline_len:
                    break
                rope_info = ensure_rope_capacity_inplace(model, rope_snapshot, seq_len + args.chunk_size)
                input_ids = _make_synthetic_input_ids(tokenizer, seq_len, device)
                res = _measure_baseline_dynamic_cache(model, input_ids, args.chunk_size, device)
                res.update(rope_info)
                del input_ids
                report["baseline_dynamic_cache"].append(res)
                _save_json_atomic(out_path, report)
                if res["oom"]:
                    print(
                        f"  seq={seq_len:>7d} ({res['rope_type']}) | OOM (peak={res['peak_vram_mb']:.1f} MB): {res['error']}",
                        flush=True,
                    )
                    break
                print(
                    f"  seq={seq_len:>7d} ({res['rope_type']}) | {res['prefill_tok_per_sec']:>9.1f} tok/s | "
                    f"kv={res['kv_cache_mb']:>8.2f} MB | peak={res['peak_vram_mb']:>8.1f} MB",
                    flush=True,
                )

        print("\n=== Phase 2: sSAM RingSinkWindowCache Linear Prefill ===", flush=True)
        for seq_len in lengths:
            rope_info = ensure_rope_capacity_inplace(model, rope_snapshot, seq_len + args.chunk_size)
            input_ids = _make_synthetic_input_ids(tokenizer, seq_len, device)
            res = _measure_ssam_prefill(
                model,
                input_ids,
                sink_size=args.sink_size,
                window_size=args.window_size,
                chunk_size=args.chunk_size,
                device=device,
            )
            res.update(rope_info)
            del input_ids
            report["ssam_ring_cache"].append(res)
            _save_json_atomic(out_path, report)
            print(
                f"  seq={seq_len:>7d} ({res['rope_type']}) | {res['prefill_tok_per_sec']:>9.1f} tok/s | "
                f"phys_kv={res['physical_kv_len']:>4d} | kv={res['kv_cache_mb']:>7.3f} MB | "
                f"peak={res['peak_vram_mb']:>8.1f} MB | idx={res['index_cpu_ms']:>6.2f} ms / "
                f"{res['index_heap_mib']:>5.2f} MiB",
                flush=True,
            )
    finally:
        restore_native_rope_inplace(model, rope_snapshot)

    _save_json_atomic(out_path, report)
    print(f"\n[DONE] Saved OOM scaling report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
