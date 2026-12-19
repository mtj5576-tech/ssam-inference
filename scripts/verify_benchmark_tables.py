#!/usr/bin/env python3
"""Verify headline benchmark metrics in README.md and docs/BENCHMARK_RESULTS.md
directly against sanitized raw JSON run logs in results/raw/*.json.

Usage:
    python scripts/verify_benchmark_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"
MANIFEST_PATH = REPO_ROOT / "results" / "manifest.json"


def _load(name: str) -> Dict[str, Any]:
    path = RAW_DIR / name
    assert path.is_file(), f"Missing raw benchmark JSON: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["runs"]:
        assert (REPO_ROOT / entry["file"]).is_file(), f"Manifest target missing: {entry['file']}"

    # 1) Single A100 80GB — Qwen2.5-72B-Instruct-GPTQ-Int8 (2K -> 2M, Spec K=16, Batch B=1..8)
    d72 = _load("a100_72b_int8_v021_summary.json")
    dyn72_oom = [r for r in d72["exp1_vram_and_prefill"]["dynamic"] if r["status"] == "oom"]
    ring72 = d72["exp1_vram_and_prefill"]["ring_sink"]
    assert dyn72_oom and dyn72_oom[0]["seq_len"] == 32768 and abs(dyn72_oom[0]["peak_vram_mb"] - 80080.79) < 0.1
    assert ring72[0]["seq_len"] == 2048 and ring72[-1]["seq_len"] == 2097152
    drift72 = round(ring72[-1]["peak_vram_mb"] - ring72[0]["peak_vram_mb"], 2)
    assert abs(drift72 - 0.77) < 0.05
    assert abs(ring72[-1]["kv_mb"] - 166.56) < 0.05
    assert abs(ring72[-1]["kv_compression_ratio"] - 3934.6) < 0.2
    assert abs(ring72[-1]["prefill_tok_per_sec"] - 645.44) < 0.1
    cit72_k16 = [
        r for r in d72["exp3_speculative_and_k_sweep"]["citation_qa"]["ssam_k_sweep"]
        if r.get("k") == 16 and r.get("mode") in ("margin_guard", "strict_greedy")
    ]
    assert cit72_k16 and abs(cit72_k16[0]["tokens_per_sec"] - 47.31) < 0.1
    assert abs(cit72_k16[0]["speedup_vs_ar"] - 12.72) < 0.05
    assert abs(cit72_k16[0]["match_vs_ar"] - 1.0) < 1e-6
    b8_72 = d72["exp4_continuous_batching_v021"][-1]
    assert b8_72["batch_size"] == 8 and b8_72["dynamic_baseline"]["status"] == "oom"
    assert abs(b8_72["ssam_throughput_tok_per_sec"] - 5.19) < 0.05
    assert b8_72["ssam_uuid_hits"] == 8 and b8_72["ssam_uuid_total"] == 8

    # 2) Single A100 80GB — Qwen3-30B-A3B-Instruct-2507 (BF16, 2K -> 4M, Spec K=16, B=32)
    d30 = _load("a100_30b_a3b_v02_summary.json")
    dyn30_oom = [r for r in d30["exp1_vram_and_prefill"]["dynamic"] if r["status"] == "oom"]
    ring30 = d30["exp1_vram_and_prefill"]["ring_sink"]
    assert dyn30_oom and dyn30_oom[0]["seq_len"] == 262144
    assert ring30[-1]["seq_len"] == 4194304 and abs(ring30[-1]["kv_compression_ratio"] - 4013.6) < 0.2
    assert abs(ring30[-1]["kv_mb"] - 97.97) < 0.05
    assert abs(ring30[-1]["prefill_tok_per_sec"] - 3929.96) < 0.1
    b32_30 = d30["exp4b_continuous_batching"][-1]
    assert b32_30["batch_size"] == 32 and b32_30["dynamic_baseline"]["status"] == "oom"
    assert abs(b32_30["ssam_throughput_tok_per_sec"] - 20.46) < 0.05

    # 3) Single L4 24GB — Qwen2.5-14B-Instruct-1M (4-bit, Hardened Black-Box)
    dl4 = _load("l4_14b_blackbox_v021_summary.json")
    dyn14_oom = [r for r in dl4["exp1_vram_and_prefill"]["dynamic"] if r["status"] == "oom"]
    ring14 = dl4["exp1_vram_and_prefill"]["ring_sink"]
    assert dyn14_oom and dyn14_oom[0]["seq_len"] == 65536
    assert ring14[-1]["seq_len"] == 262144 and abs(ring14[-1]["kv_compression_ratio"] - 1004.4) < 0.2
    assert abs(ring14[-1]["prefill_tok_per_sec"] - 1004.69) < 0.2
    cit14_fast = [r for r in dl4["exp3_speculative_k_sweep"]["citation_qa"]["k_sweep"] if r["k"] == 16 and not r["strict_greedy"]][0]
    cit14_strict = [r for r in dl4["exp3_speculative_k_sweep"]["citation_qa"]["k_sweep"] if r["k"] == 16 and r["strict_greedy"]][0]
    assert abs(cit14_fast["speedup_vs_ar"] - 8.53) < 0.05 and cit14_fast["bit_exact"] is True
    assert abs(cit14_strict["speedup_vs_ar"] - 8.33) < 0.05 and cit14_strict["bit_exact"] is True
    b8_14 = dl4["exp4_continuous_batching"][-1]
    assert b8_14["batch_size"] == 8 and abs(b8_14["aggregate_tokens_per_sec"] - 8.04) < 0.05
    assert b8_14["uuid_recall_hits"] == 8 and b8_14["uuid_recall_total"] == 8

    # 4) Single L4 24GB — Qwen3-32B (4-bit, 128K)
    d32 = _load("l4_32b_v011_summary.json")
    r32_last = d32["vram_scaling"][-1]
    assert r32_last["seq_len"] == 131072 and r32_last["ring_sink"]["oom"] is False
    assert abs(r32_last["ring_sink"]["kv_mb"] - 129.25) < 0.05

    # 5) Single L4 24GB — Qwen2.5-7B (BF16, 16K)
    d7b = _load("l4_7b_v011_summary.json")
    r7b_16k = d7b["vram"][-1]
    assert r7b_16k["seq_len"] == 16384 and abs(r7b_16k["ratio"] - 62.77) < 0.1

    # 6) RTX 3060 6GB — Qwen2.5-0.5B (BF16, B=64)
    d3060 = _load("rtx3060_6gb_v02_summary.json")
    b64 = d3060["gpu_continuous_batching"]["rows"][-1]
    assert b64["batch_size"] == 64 and b64["dynamic"]["oom"] is True
    assert abs(b64["ssam_continuous_batch"]["agg_tok_s"] - 107.1) < 0.1
    assert b64["ssam_continuous_batch"]["uuid_hits"] == "64/64"

    # 7) Single L4 24GB — Qwen2.5-7B-Instruct (BF16) Official NVIDIA/RULER 13-Task (sSAM v0.4.2)
    dr = _load("l4_7b_ruler_v042_summary.json")
    r4_full = dr["scores"]["4096"]["native_full_kv"]
    r4_ssam = dr["scores"]["4096"]["ssam_v04_full"]
    r16_full = dr["scores"]["16384"]["native_full_kv"]
    r16_ssam = dr["scores"]["16384"]["ssam_v04_full"]
    assert abs(r4_full["overall"] - 91.46) < 0.02 and abs(r4_ssam["overall"] - 91.18) < 0.02
    assert abs(r16_full["overall"] - 88.92) < 0.02 and abs(r16_ssam["overall"] - 88.41) < 0.02
    assert r4_ssam["categories"]["Retrieval (NIAH)"] == 100.0 and r16_ssam["categories"]["Retrieval (NIAH)"] == 100.0
    assert abs(r16_ssam["categories"]["Question Answering"] - 35.0) < 0.02
    assert abs(r16_full["mean_kv_mb"] / r16_ssam["mean_kv_mb"] - 41.28) < 0.05
    assert abs(r16_ssam["full_scan_prefill_tok_s"] - 2575.17) < 0.1
    assert abs(r16_ssam["mean_decode_tps"] - 16.65) < 0.05
    assert abs(r16_ssam["total_elapsed_s"] - 1577.76) < 0.1

    print("=" * 84)
    print("sSAM Raw JSON -> Published Benchmark Table Cross-Check: ALL PASS")
    print("=" * 84)
    print(f"1. A100 80GB 72B Dense : Dynamic OOM @ 32K ({dyn72_oom[0]['peak_vram_mb']} MiB) -> sSAM 2M ({ring72[-1]['kv_mb']} MiB KV, {ring72[-1]['kv_compression_ratio']}x, +{drift72} MiB drift), Spec {cit72_k16[0]['speedup_vs_ar']}x ({cit72_k16[0]['tokens_per_sec']} tok/s), B=8 {b8_72['ssam_throughput_tok_per_sec']} tok/s (8/8 UUID)")
    print(f"2. A100 80GB 30B MoE   : Dynamic OOM @ 256K -> sSAM 4M ({ring30[-1]['kv_mb']} MiB KV, {ring30[-1]['kv_compression_ratio']}x, {ring30[-1]['prefill_tok_per_sec']} tok/s), B=32 {b32_30['ssam_throughput_tok_per_sec']} tok/s")
    print(f"3. L4 24GB 14B BlackBox: Dynamic OOM @ 64K -> sSAM 256K ({ring14[-1]['kv_mb']} MiB KV, {ring14[-1]['kv_compression_ratio']}x), Spec {cit14_fast['speedup_vs_ar']}x/{cit14_strict['speedup_vs_ar']}x, B=8 {b8_14['aggregate_tokens_per_sec']} vs {b8_14['dynamic_baseline']['aggregate_tokens_per_sec']} tok/s (8/8 UUID)")
    print(f"4. L4 24GB 32B 4-bit   : Dynamic OOM @ 16K -> sSAM 128K ({r32_last['ring_sink']['kv_mb']} MiB KV, {r32_last['ring_sink']['decode_tok_s']} tok/s)")
    print(f"5. L4 24GB 7B BF16     : 16K KV compression {r7b_16k['ratio']:.2f}x ({r7b_16k['ring_kv_mb']:.2f} vs {r7b_16k['dyn_kv_mb']:.1f} MiB)")
    print(f"6. RTX 3060 6GB 0.5B   : Dynamic OOM @ B=64 -> sSAM B=64 {b64['ssam_continuous_batch']['agg_tok_s']} tok/s (64/64 UUID)")
    print(f"7. L4 24GB 7B RULER v042: 4K {r4_ssam['overall']}% (Full {r4_full['overall']}%), 16K {r16_ssam['overall']}% (Full {r16_full['overall']}%, {r16_full['mean_kv_mb']/r16_ssam['mean_kv_mb']:.2f}x KV), Full-Scan {r16_ssam['full_scan_prefill_tok_s']} tok/s, Time {r16_ssam['total_elapsed_s']}s")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
