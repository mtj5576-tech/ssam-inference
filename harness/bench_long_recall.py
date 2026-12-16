#!/usr/bin/env python3
"""Black-box ultra-long context recall, 3x overwrite, and boundary-heal benchmark.

Evaluates:
1. Exact UUID recall after evicting >95% of prompt history from RingSinkWindowCache
   (ablation: enable_memory=False vs enable_memory=True).
2. Three-time variable overwrite verifying recency priority (v1 -> v2 -> v3).
3. Trailing-space tokenization boundary healing ablation
   (enable_boundary_heal=False vs enable_boundary_heal=True).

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


FILLER_SENTENCES: List[str] = [
    "Telemetry packet confirmed nominal thermal margin across rack bay seventeen.",
    "Scheduled storage compaction completed without queue contention or dropped frames.",
    "Periodic checkpoint verification matched expected digest across all active shards.",
    "Network fabric latency remained within steady state bounds during routine sync.",
    "Background scheduler rotated audit logs and reclaimed idle staging buffers.",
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


def _build_filler_text(tokenizer: Any, target_tokens: int) -> str:
    unit = " ".join(FILLER_SENTENCES) + "\n"
    unit_ids = tokenizer.encode(unit, add_special_tokens=False)
    repeats = max(1, (target_tokens // max(len(unit_ids), 1)) + 1)
    text = unit * repeats
    ids = tokenizer.encode(text, add_special_tokens=False)[:target_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True)


def _run_case(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    prompt: str,
    expected: str,
    sink_size: int,
    window_size: int,
    chunk_size: int,
    max_new_tokens: int,
    enable_memory: bool,
    enable_boundary_heal: bool,
    boundary_token_ids: Any,
) -> Dict[str, Any]:
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = int(input_ids.shape[1])

    cache = ssam.RingSinkWindowCache(sink_size=sink_size, window_size=window_size, draft_capacity=0)
    cfg = ssam.SpeculativeConfig(
        max_draft_k=1,
        do_sample=False,
        strict_greedy=False,
        enable_memory=enable_memory,
        enable_boundary_heal=enable_boundary_heal,
        boundary_token_ids=boundary_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )

    res = ssam.sam_generate(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        config=cfg,
        cache=cache,
        chunk_size=chunk_size,
        tokenizer=tokenizer,
    )

    gen_ids = (
        res.generated_ids[0].tolist()
        if isinstance(res.generated_ids, torch.Tensor) and res.generated_ids.dim() == 2
        else (res.generated_ids.tolist() if isinstance(res.generated_ids, torch.Tensor) else [int(x) for x in res.generated_ids])
    )
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    phys_len = int(cache.physical_seq_length())
    evicted_ratio = max(0.0, 1.0 - float(phys_len) / float(max(prompt_len, 1)))
    exact_match = expected in generated_text

    return {
        "prompt_tokens": prompt_len,
        "physical_kv_len": phys_len,
        "evicted_history_ratio": round(evicted_ratio, 4),
        "enable_memory": enable_memory,
        "enable_boundary_heal": enable_boundary_heal,
        "expected": expected,
        "generated_preview": generated_text[:160],
        "exact_match": exact_match,
        "elapsed_sec": round(float(res.elapsed_sec), 4),
        "tokens_per_sec": round(float(res.tokens_per_sec), 2),
        "kv_cache_mb": round(float(res.kv_cache_mb), 3),
        "peak_vram_mb": round(float(res.peak_vram_mb), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="sSAM black-box long-context recall & overwrite benchmark")
    parser.add_argument("--model-path", required=True, help="Local directory containing HuggingFace model weights")
    parser.add_argument("--context-len", type=int, default=16384, help="Approximate filler token length")
    parser.add_argument("--sink-size", type=int, default=4, help="Attention sink token count")
    parser.add_argument("--window-size", type=int, default=256, help="Sliding ring window token count")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum generated tokens per probe")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model compute dtype",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--output", default="./results/long_recall.json", help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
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
    filler_full = _build_filler_text(tokenizer, args.context_len)
    filler_third = _build_filler_text(tokenizer, max(args.window_size * 4, args.context_len // 3))

    # Case 1: Long-range exact UUID recall (evicted >95% history)
    uuid_target = "7f9c2a14-8b3d-4e61-a502-91c4d8e7f301"
    prompt_uuid = (
        "System Registry Record:\n"
        f"PRIMARY_ARCHIVE_UUID={uuid_target}\n"
        "--- LOG STREAM START ---\n"
        f"{filler_full}\n"
        "--- LOG STREAM END ---\n"
        "Retrieve exact value:\n"
        "PRIMARY_ARCHIVE_UUID="
    )

    # Case 2: 3x variable overwrite (latest write must win)
    v1 = "ALPHA-1049-OLD"
    v2 = "BETA-2088-MID"
    v3 = "GAMMA-9941-FINAL"
    prompt_overwrite = (
        "Configuration History:\n"
        f"ACTIVE_SESSION_KEY={v1}\n"
        f"{filler_third}\n"
        f"ACTIVE_SESSION_KEY={v2}\n"
        f"{filler_third}\n"
        f"ACTIVE_SESSION_KEY={v3}\n"
        f"{filler_third}\n"
        "Current configuration:\n"
        "ACTIVE_SESSION_KEY="
    )

    # Case 3: Trailing-space tokenization boundary mismatch healing
    heal_target = "ZXQ-4821-HEALED-907"
    prompt_heal = (
        "Audit Reference Table:\n"
        f"VERIFIED_RELEASE_CODE: {heal_target}\n"
        f"{filler_full}\n"
        "Repeat verified release code:\n"
        "VERIFIED_RELEASE_CODE: "
    )

    results: Dict[str, Any] = {
        "benchmark": "long_recall",
        "ssam_version": ssam.__version__,
        "model_path": args.model_path,
        "device": str(device),
        "sink_size": args.sink_size,
        "window_size": args.window_size,
        "context_len": args.context_len,
        "cases": {},
    }

    cases_plan = [
        ("uuid_recall_memory_off", prompt_uuid, uuid_target, False, True),
        ("uuid_recall_memory_on", prompt_uuid, uuid_target, True, True),
        ("overwrite_3x_memory_on", prompt_overwrite, v3, True, True),
        ("boundary_heal_off", prompt_heal, heal_target, True, False),
        ("boundary_heal_on", prompt_heal, heal_target, True, True),
    ]

    for name, prompt, expected, mem_flag, heal_flag in cases_plan:
        print(f"\n[RUN] {name} (memory={mem_flag}, boundary_heal={heal_flag})", flush=True)
        res = _run_case(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            expected=expected,
            sink_size=args.sink_size,
            window_size=args.window_size,
            chunk_size=args.chunk_size,
            max_new_tokens=args.max_new_tokens,
            enable_memory=mem_flag,
            enable_boundary_heal=heal_flag,
            boundary_token_ids=boundary_ids,
        )
        if name == "overwrite_3x_memory_on":
            res["stale_v1_present"] = v1 in res["generated_preview"]
            res["stale_v2_present"] = v2 in res["generated_preview"]
        results["cases"][name] = res
        print(
            f"  match={res['exact_match']} | evicted={res['evicted_history_ratio']*100:.2f}% | "
            f"phys_kv={res['physical_kv_len']} | preview={res['generated_preview']!r}",
            flush=True,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass
    print(f"\n[DONE] Saved long-recall report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
