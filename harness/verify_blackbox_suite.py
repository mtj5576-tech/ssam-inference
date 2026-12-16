#!/usr/bin/env python3
"""Self-contained, offline black-box verification suite for sSAM.

Runs on CPU or GPU with zero network access using a tiny synthetic
Qwen2ForCausalLM and a space-aware synthetic tokenizer. Verifies:
  (a) Binary black-box boundary & zero source/internal-symbol exposure
  (b) RingSinkWindowCache(4, 32) + chunked_prefill constant KV length & memory
  (c) benchmark_index_overhead(65536) millisecond latency & MB-scale heap
  (d) >90% evicted history exact UUID recall, trailing-space long/5-token short
      key boundary healing, and copy-boundary newline stop
  (e) sam_generate speculative decoding (100% bit-exact strict_greedy vs fair
      Ring AR, plus do_sample=True)
  (f) ContinuousBatchEngine B=4 wavefront batching + 4/4 (100%) UUID recall
  (g) make_hf_components integration with HuggingFace model.generate()

Exits with code 0 and prints a [PASS] summary only when all checks succeed.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

import ssam


class SyntheticSpaceTokenizer:
    """Offline synthetic tokenizer with BPE-like space-prefixed tokens."""

    def __init__(self) -> None:
        self.pad_token_id: int = 0
        self.eos_token_id: int = 1
        self.bos_token_id: int = 2
        self.pad_token: str = "<pad>"
        self.eos_token: str = "<eos>"
        self.bos_token: str = "<bos>"
        self.vocab_size: int = 256

        self._id_to_str: Dict[int, str] = {
            0: "<pad>",
            1: "<eos>",
            2: "<bos>",
            9: "\t",
            10: "\n",
            13: "\r",
            32: " ",
        }
        for code in range(33, 127):
            self._id_to_str[code] = chr(code)

        # Space-prefixed tokens emulating Qwen2/tiktoken BPE boundary splits:
        # e.g., history "KEY: 7F9C" -> [..., ":", " 7", "F", ...]
        # while query "KEY: " ends with [..., ":", " "] (token 32).
        space_prefixed = [
            " 0", " 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9",
            " A", " B", " C", " D", " E", " F", " G", " H", " I", " J",
            " K", " L", " M", " N", " O", " P", " Q", " R", " S", " T",
            " U", " V", " W", " X", " Y", " Z",
            " a", " b", " c", " d", " e", " f", " g", " h", " i", " j",
            " k", " l", " m", " n", " o", " p", " q", " r", " s", " t",
            " u", " v", " w", " x", " y", " z",
            "\n\n",
        ]
        next_id = 128
        for tok in space_prefixed:
            self._id_to_str[next_id] = tok
            next_id += 1

        # Fill remaining IDs up to 255 with unused placeholders
        for tid in range(256):
            if tid not in self._id_to_str:
                self._id_to_str[tid] = f"<u{tid}>"

        self._str_to_id: Dict[str, int] = {v: k for k, v in self._id_to_str.items()}
        self._sorted_multi: List[str] = sorted(
            [s for s in self._str_to_id if len(s) > 1 and not s.startswith("<")],
            key=len,
            reverse=True,
        )

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._str_to_id)

    def convert_ids_to_tokens(self, ids: Union[int, Sequence[int]]) -> Union[str, List[str]]:
        if isinstance(ids, int):
            return self._id_to_str.get(ids, "<unk>")
        return [self._id_to_str.get(int(i), "<unk>") for i in ids]

    def convert_tokens_to_ids(self, tokens: Union[str, Sequence[str]]) -> Union[int, List[int]]:
        if isinstance(tokens, str):
            return self._str_to_id.get(tokens, 0)
        return [self._str_to_id.get(t, 0) for t in tokens]

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_tensors: str | None = None,
    ) -> Union[List[int], torch.Tensor]:
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for multi in self._sorted_multi:
                if text.startswith(multi, i):
                    ids.append(self._str_to_id[multi])
                    i += len(multi)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                ids.append(self._str_to_id.get(ch, 32))
                i += 1
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(
        self,
        token_ids: Union[int, Sequence[int], torch.Tensor],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        if isinstance(token_ids, int):
            seq = [token_ids]
        elif isinstance(token_ids, torch.Tensor):
            seq = token_ids.reshape(-1).tolist()
        else:
            seq = [int(x) for x in token_ids]
        specials = {self.pad_token_id, self.eos_token_id, self.bos_token_id}
        parts: List[str] = []
        for tid in seq:
            if skip_special_tokens and tid in specials:
                continue
            parts.append(self._id_to_str.get(int(tid), ""))
        return "".join(parts)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
    ) -> Dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens, return_tensors=return_tensors)
        return {"input_ids": ids}


def _build_synthetic_model(device: torch.device) -> Qwen2ForCausalLM:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = Qwen2ForCausalLM(cfg).to(device)
    model.eval()
    return model


def _build_lowercase_filler(length_chars: int = 440) -> str:
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau "
    return (base * ((length_chars // len(base)) + 2))[:length_chars]


def _to_id_list(t: Any) -> List[int]:
    if isinstance(t, torch.Tensor):
        return t[0].tolist() if t.dim() == 2 else t.tolist()
    return [int(x) for x in t]


def _check_a_blackbox_boundary() -> None:
    print("[CHECK A] Binary black-box boundary & public API surface ...", flush=True)
    assert isinstance(ssam.__version__, str) and ssam.__version__ == "0.2.1", (
        f"Unexpected ssam.__version__: {ssam.__version__!r}"
    )

    required_public = [
        "RingSinkWindowCache",
        "chunked_prefill",
        "build_physical_causal_mask",
        "model_cache_kwargs",
        "cache_memory_mb",
        "boundary_token_ids_from_tokenizer",
        "SpeculativeConfig",
        "SpeculativeResult",
        "sam_generate",
        "ContinuousBatchEngine",
        "BatchRunResult",
        "RequestResult",
        "make_hf_components",
        "benchmark_index_overhead",
    ]
    for name in required_public:
        assert hasattr(ssam, name), f"Missing required public API symbol: ssam.{name}"

    allowed_public = set(required_public) | {"__version__"}
    exposed_public = {a for a in dir(ssam) if not a.startswith("_")}
    unexpected_public = sorted(exposed_public - allowed_public)
    assert not unexpected_public, f"Unexpected public symbols exposed on ssam: {unexpected_public}"

    pkg_dir = Path(ssam.__file__).resolve().parent
    forbidden_exts = {".c", ".cpp", ".cc", ".h", ".hpp", ".pyx", ".pxd", ".rs"}
    so_files = []
    for item in pkg_dir.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(pkg_dir)
        assert item.suffix.lower() not in forbidden_exts, f"Forbidden source file in package: {rel}"
        if item.suffix.lower() == ".py":
            assert rel == Path("__init__.py"), f"Unexpected business .py file in package: {rel}"
        elif item.suffix.lower() == ".so":
            so_files.append(item.name)
    assert len(so_files) == 2, f"Expected exact 2-binary compiled layout, got {sorted(so_files)}"

    print("  [OK] Exactly 2 hardened compiled .so extensions, zero business .py/.c/.rs, strict 14-symbol public API.", flush=True)


def _check_b_ring_cache_constant_memory(model: Qwen2ForCausalLM, device: torch.device) -> None:
    print("[CHECK B] RingSinkWindowCache(4, 32) + chunked_prefill constant physical KV ...", flush=True)
    cache = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=0)
    gen = torch.Generator(device="cpu").manual_seed(101)
    ids_1 = torch.randint(33, 120, (1, 256), generator=gen, dtype=torch.long).to(device)
    ids_2 = torch.randint(33, 120, (1, 256), generator=gen, dtype=torch.long).to(device)

    with torch.inference_mode():
        logits_1 = ssam.chunked_prefill(model, ids_1, cache, chunk_size=64)
    assert logits_1.shape[-1] == 256
    assert cache.get_seq_length() == 256, f"Expected logical length 256, got {cache.get_seq_length()}"
    phys_1 = cache.physical_seq_length()
    assert phys_1 <= 37, f"Physical KV length exceeded 37: {phys_1}"
    mem_bytes_1 = cache.memory_bytes()
    mem_mb_1 = cache.memory_mb()
    assert mem_bytes_1 > 0 and mem_mb_1 > 0.0
    assert abs(ssam.cache_memory_mb(cache) - mem_mb_1) < 1e-6

    with torch.inference_mode():
        _ = ssam.chunked_prefill(model, ids_2, cache, chunk_size=64)
    assert cache.get_seq_length() == 512, f"Expected logical length 512, got {cache.get_seq_length()}"
    phys_2 = cache.physical_seq_length()
    assert phys_2 <= 37, f"Physical KV length exceeded 37 after 512 tokens: {phys_2}"
    assert cache.memory_bytes() == mem_bytes_1, (
        f"KV memory grew from {mem_bytes_1} to {cache.memory_bytes()} bytes"
    )

    cache.reset()
    assert cache.get_seq_length() == 0 and cache.physical_seq_length() == 0
    print(f"  [OK] 256->512 tokens locked at phys_kv={phys_2} <= 37, constant {mem_mb_1:.4f} MB.", flush=True)


def _check_c_rust_index_overhead() -> None:
    print("[CHECK C] benchmark_index_overhead(65536) with independent external wall-clock ...", flush=True)
    t0 = time.perf_counter()
    elapsed_ms, heap_mib = ssam.benchmark_index_overhead(65536)
    ext_wall_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms > 0.0 and elapsed_ms < 5000.0, f"Unexpected index latency: {elapsed_ms} ms"
    assert ext_wall_ms > 0.0 and ext_wall_ms < 5000.0, f"External wall-clock exceeded limit: {ext_wall_ms:.2f} ms"
    assert elapsed_ms <= ext_wall_ms * 1.05 + 1.0, (
        f"Reported latency ({elapsed_ms:.2f} ms) inconsistent with external wall-clock ({ext_wall_ms:.2f} ms)"
    )
    assert heap_mib > 0.0 and heap_mib < 64.0, f"Unexpected index memory: {heap_mib} MiB"
    print(
        f"  [OK] 65536 tokens indexed in {elapsed_ms:.2f} ms (external wall-clock {ext_wall_ms:.2f} ms) "
        f"using {heap_mib:.2f} MiB.",
        flush=True,
    )


def _check_d_recall_heal_and_copy_boundary(
    model: Qwen2ForCausalLM,
    tokenizer: SyntheticSpaceTokenizer,
    device: torch.device,
) -> None:
    print("[CHECK D] >90% evicted recall, trailing-space long/5-tok short heal, copy-boundary stop ...", flush=True)
    boundary_ids = ssam.boundary_token_ids_from_tokenizer(tokenizer, paragraph_only=False)
    assert 10 in boundary_ids, "Newline token (id=10) should be included in boundary_token_ids"
    filler = _build_lowercase_filler(440)

    # D1: Exact UUID recall + copy-boundary newline stop (enable_memory=False vs True)
    uuid_val = "9A4E-7B21-C805"
    next_line_sentinel = "FORBIDDEN_NEXT_LINE_LEAK"
    prompt_exact = (
        f"SINK\nARCHIVE_UUID={uuid_val}\n{next_line_sentinel}\n"
        f"{filler}\n"
        "ARCHIVE_UUID="
    )
    ids_exact = tokenizer.encode(prompt_exact, return_tensors="pt").to(device)
    assert ids_exact.shape[1] > 400, "Prompt must exceed 10x physical window (>90% eviction)"

    # Control: memory OFF
    cache_off = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=0)
    cfg_off = ssam.SpeculativeConfig(
        max_draft_k=1,
        do_sample=False,
        enable_memory=False,
        enable_boundary_heal=True,
        boundary_token_ids=boundary_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    res_off = ssam.sam_generate(
        model, ids_exact, max_new_tokens=32, config=cfg_off, cache=cache_off, chunk_size=64, tokenizer=tokenizer
    )
    text_off = tokenizer.decode(_to_id_list(res_off.generated_ids), skip_special_tokens=True)
    assert uuid_val not in text_off, f"Control (memory=False) unexpectedly recalled UUID: {text_off!r}"

    # Treatment: memory ON
    cache_on = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=0)
    cfg_on = ssam.SpeculativeConfig(
        max_draft_k=1,
        do_sample=False,
        enable_memory=True,
        enable_boundary_heal=True,
        boundary_token_ids=boundary_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    res_on = ssam.sam_generate(
        model, ids_exact, max_new_tokens=32, config=cfg_on, cache=cache_on, chunk_size=64, tokenizer=tokenizer
    )
    text_on = tokenizer.decode(_to_id_list(res_on.generated_ids), skip_special_tokens=True)
    assert uuid_val in text_on, f"Memory=True failed exact UUID recall! Got: {text_on!r}"
    assert next_line_sentinel not in text_on, (
        f"Copy-boundary newline stop failed (leaked next line)! Got: {text_on!r}"
    )

    # D2: Trailing-space tokenization misalignment on LONG key (>= 12 tokens)
    long_val = "7F9C2A14B6"
    prompt_long_heal = (
        f"SINK\nLONG_VAULT_KEY: {long_val}\n"
        f"{filler}\n"
        "LONG_VAULT_KEY: "
    )
    ids_long = tokenizer.encode(prompt_long_heal, return_tensors="pt").to(device)
    assert int(ids_long[0, -1].item()) == 32, "Expected trailing standalone space token (32)"
    cache_long = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=0)
    res_long = ssam.sam_generate(
        model, ids_long, max_new_tokens=20, config=cfg_on, cache=cache_long, chunk_size=64, tokenizer=tokenizer
    )
    text_long = tokenizer.decode(_to_id_list(res_long.generated_ids), skip_special_tokens=True)
    assert long_val in text_long, f"Trailing-space LONG key heal failed! Got: {text_long!r}"

    # D3: Trailing-space tokenization misalignment on 5-token SHORT key ("ID07:")
    short_key = "ID07:"
    assert len(tokenizer.encode(short_key)) == 5, "Short key must be exactly 5 tokens"
    short_val = "8K4M9P2X"
    prompt_short_heal = (
        f"SINK\n{short_key} {short_val}\n"
        f"{filler}\n"
        f"{short_key} "
    )
    ids_short = tokenizer.encode(prompt_short_heal, return_tensors="pt").to(device)
    assert int(ids_short[0, -1].item()) == 32, "Expected trailing standalone space token (32)"
    cache_short = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=0)
    res_short = ssam.sam_generate(
        model, ids_short, max_new_tokens=16, config=cfg_on, cache=cache_short, chunk_size=64, tokenizer=tokenizer
    )
    text_short = tokenizer.decode(_to_id_list(res_short.generated_ids), skip_special_tokens=True)
    assert short_val in text_short, f"Trailing-space 5-token SHORT key heal failed! Got: {text_short!r}"

    print(
        "  [OK] Exact UUID recall (OFF=False, ON=True), long-key & 5-tok short-key heal, "
        "and newline copy-boundary stop verified.",
        flush=True,
    )


def _run_fair_ar_reference(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    sink_size: int,
    window_size: int,
    draft_capacity: int,
    chunk_size: int,
    eos_token_id: int,
    device: torch.device,
) -> List[int]:
    cache = ssam.RingSinkWindowCache(sink_size=sink_size, window_size=window_size, draft_capacity=draft_capacity)
    generated: List[int] = []
    with torch.inference_mode():
        logits = ssam.chunked_prefill(model, input_ids, cache, chunk_size=chunk_size)
        last_logits = logits[:, -1, :] if logits.ndim == 3 else logits
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        generated.append(next_tok)
        for _ in range(max_new_tokens - 1):
            if next_tok == eos_token_id:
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
    return generated


def _run_native_full_kv_reference(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    device: torch.device,
) -> List[int]:
    """Pure HuggingFace DynamicCache greedy reference with zero sSAM components."""
    cache = DynamicCache()
    generated: List[int] = []
    with torch.inference_mode():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        generated.append(next_tok)
        for _ in range(max_new_tokens - 1):
            if next_tok == eos_token_id:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            out = model(input_ids=step_ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)
    return generated


def _check_e_speculative_decoding(
    model: Qwen2ForCausalLM,
    tokenizer: SyntheticSpaceTokenizer,
    device: torch.device,
) -> None:
    print("[CHECK E] sam_generate speculative decoding (full-KV & Fair Ring parity + stochastic TVD) ...", flush=True)
    # E1: In-window non-evicted 100% bit-exact parity vs pure HuggingFace DynamicCache
    short_unit = "K1=AB;K2=CD;"
    inwin_prompt = short_unit * 3 + "K1="
    inwin_ids = tokenizer.encode(inwin_prompt, return_tensors="pt").to(device)
    inwin_new = 16
    assert int(inwin_ids.shape[1]) + inwin_new <= 128

    native_full_kv_ids = _run_native_full_kv_reference(
        model=model,
        input_ids=inwin_ids,
        max_new_tokens=inwin_new,
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )
    cache_inwin = ssam.RingSinkWindowCache(sink_size=4, window_size=128, draft_capacity=8)
    cfg_inwin = ssam.SpeculativeConfig(
        max_draft_k=8,
        min_match_len=4,
        adaptive_k=True,
        do_sample=False,
        strict_greedy=True,
        enable_memory=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    res_inwin = ssam.sam_generate(
        model=model,
        input_ids=inwin_ids,
        max_new_tokens=inwin_new,
        config=cfg_inwin,
        cache=cache_inwin,
        chunk_size=64,
        tokenizer=tokenizer,
    )
    inwin_spec_ids = _to_id_list(res_inwin.generated_ids)
    assert inwin_spec_ids == native_full_kv_ids, (
        f"In-window strict_greedy mismatch vs vanilla HF DynamicCache!\n"
        f"  HF_FULL_KV: {native_full_kv_ids}\n  SSAM_SPEC : {inwin_spec_ids}"
    )

    # E2: Evicted regime 100% bit-exact parity vs isomorphic Fair Ring AR
    unit = "BLOCK_01=AABBCCDD;BLOCK_02=EEFFGGHH;"
    prompt_text = unit * 4 + "BLOCK_01="
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    max_new = 24

    ar_ids = _run_fair_ar_reference(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new,
        sink_size=4,
        window_size=32,
        draft_capacity=8,
        chunk_size=64,
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )

    cache_spec = ssam.RingSinkWindowCache(sink_size=4, window_size=32, draft_capacity=8)
    cfg_greedy = ssam.SpeculativeConfig(
        max_draft_k=8,
        min_match_len=4,
        adaptive_k=True,
        do_sample=False,
        strict_greedy=True,
        enable_memory=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    res_greedy = ssam.sam_generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=max_new,
        config=cfg_greedy,
        cache=cache_spec,
        chunk_size=64,
        tokenizer=tokenizer,
    )
    spec_ids = _to_id_list(res_greedy.generated_ids)
    assert spec_ids == ar_ids, (
        f"strict_greedy mismatch vs isomorphic Ring AR!\n  AR:   {ar_ids}\n  SPEC: {spec_ids}"
    )
    assert res_greedy.elapsed_sec > 0.0 and res_greedy.tokens_per_sec > 0.0
    assert res_greedy.kv_cache_mb > 0.0

    # E3: Full-KV stochastic speculative sampling distribution consistency vs vanilla model softmax
    torch.manual_seed(7)
    with torch.inference_mode():
        ref_logits = model(input_ids=inwin_ids, use_cache=False).logits[:, -1, :].float()
        ref_probs = torch.softmax(ref_logits, dim=-1)[0].cpu()
    n_draws = 160
    emp_counts = torch.zeros_like(ref_probs)
    cfg_samp = ssam.SpeculativeConfig(
        max_draft_k=4,
        min_match_len=4,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        enable_memory=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    for _ in range(n_draws):
        cache_samp = ssam.RingSinkWindowCache(sink_size=4, window_size=128, draft_capacity=4)
        res_samp = ssam.sam_generate(
            model=model,
            input_ids=inwin_ids,
            max_new_tokens=2,
            config=cfg_samp,
            cache=cache_samp,
            chunk_size=64,
            tokenizer=tokenizer,
        )
        tok0 = _to_id_list(res_samp.generated_ids)[0]
        assert 0 <= tok0 < int(ref_probs.numel())
        emp_counts[tok0] += 1.0
    emp_probs = emp_counts / float(n_draws)
    # Compare coarse top-8 + tail bin TVD against exact reference softmax (statistical bound for N=160)
    top_idx = torch.topk(ref_probs, k=8).indices
    mask = torch.zeros_like(ref_probs, dtype=torch.bool)
    mask[top_idx] = True
    ref_binned = torch.cat([ref_probs[top_idx], ref_probs[~mask].sum().unsqueeze(0)])
    emp_binned = torch.cat([emp_probs[top_idx], emp_probs[~mask].sum().unsqueeze(0)])
    tvd = float(0.5 * torch.abs(ref_binned - emp_binned).sum().item())
    assert tvd < 0.15, f"Stochastic speculative sampling TVD too high vs reference softmax: {tvd:.4f}"
    print(
        f"  [OK] Full-KV HF DynamicCache parity 100% ({len(inwin_spec_ids)}/{len(native_full_kv_ids)}), "
        f"Evicted Fair Ring AR 100% ({len(spec_ids)}/{len(ar_ids)}), "
        f"stochastic sampling TVD={tvd:.4f} (<0.15 over {n_draws} draws).",
        flush=True,
    )


def _check_f_continuous_batching(
    model: Qwen2ForCausalLM,
    tokenizer: SyntheticSpaceTokenizer,
) -> None:
    print("[CHECK F] ContinuousBatchEngine B=4 wavefront batching + 4/4 UUID recall ...", flush=True)
    boundary_ids = ssam.boundary_token_ids_from_tokenizer(tokenizer, paragraph_only=False)
    filler = _build_lowercase_filler(380)

    engine = ssam.ContinuousBatchEngine(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=4,
        sink_size=4,
        window_size=32,
        chunk_size=64,
        enable_memory=True,
        enable_boundary_heal=True,
        boundary_token_ids=boundary_ids,
        eos_token_id=tokenizer.eos_token_id,
    )

    expected: Dict[str, str] = {}
    for idx in range(4):
        req_id = f"batch-req-{idx}"
        secret = f"U{idx}X-{(idx + 1) * 1357:04d}-Z{idx}Q"
        expected[req_id] = secret
        prompt = (
            f"SINK\nREQ_KEY_{idx}={secret}\n"
            f"{filler}\n"
            f"REQ_KEY_{idx}="
        )
        engine.submit(tokenizer.encode(prompt), max_new_tokens=20, request_id=req_id)

    batch_res = engine.run_all()
    assert len(batch_res.results) == 4, f"Expected 4 results, got {len(batch_res.results)}"
    assert batch_res.max_physical_kv_len <= 37, (
        f"Batch max_physical_kv_len exceeded 37: {batch_res.max_physical_kv_len}"
    )
    assert batch_res.total_generated_tokens > 0 and batch_res.aggregate_tokens_per_sec > 0.0

    hits = 0
    for item in batch_res.results:
        decoded = tokenizer.decode(_to_id_list(item.generated_ids), skip_special_tokens=True)
        if expected[item.request_id] in decoded:
            hits += 1
        else:
            raise AssertionError(
                f"Concurrent recall miss for {item.request_id}: expected {expected[item.request_id]!r}, "
                f"got {decoded!r}"
            )
    assert hits == 4
    print(
        f"  [OK] B=4 concurrent recall {hits}/4 (100%), max_phys_kv={batch_res.max_physical_kv_len}, "
        f"agg={batch_res.aggregate_tokens_per_sec:.1f} tok/s.",
        flush=True,
    )


def _check_g_hf_generate_integration(
    model: Qwen2ForCausalLM,
    tokenizer: SyntheticSpaceTokenizer,
    device: torch.device,
) -> None:
    print("[CHECK G] make_hf_components + HuggingFace model.generate() parity & bounded KV ...", flush=True)
    boundary_ids = ssam.boundary_token_ids_from_tokenizer(tokenizer, paragraph_only=False)

    # G1: In-window non-evicted exact output parity vs vanilla HuggingFace model.generate()
    short_prompt = "SINK\nabcd efgh ijkl mnop"
    short_ids = tokenizer.encode(short_prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        vanilla_out = model.generate(
            input_ids=short_ids,
            max_new_tokens=12,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    cache_inwin, procs_inwin = ssam.make_hf_components(
        sink_size=4,
        window_size=128,
        eos_token_id=tokenizer.eos_token_id,
        boundary_token_ids=boundary_ids,
        tokenizer=tokenizer,
        enable_memory=False,
        enable_boundary_heal=False,
    )
    with torch.inference_mode():
        ssam_inwin_out = model.generate(
            input_ids=short_ids,
            max_new_tokens=12,
            do_sample=False,
            past_key_values=cache_inwin,
            logits_processor=procs_inwin,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    assert torch.equal(ssam_inwin_out, vanilla_out), (
        f"In-window HF model.generate() mismatch!\n"
        f"  Vanilla: {vanilla_out[0].tolist()}\n  sSAM   : {ssam_inwin_out[0].tolist()}"
    )

    # G2: Evicted long-prompt model.generate() bounded physical KV verification
    cache, logits_processors = ssam.make_hf_components(
        sink_size=4,
        window_size=32,
        eos_token_id=tokenizer.eos_token_id,
        boundary_token_ids=boundary_ids,
        tokenizer=tokenizer,
        enable_boundary_heal=True,
    )
    prompt = "SINK\n" + _build_lowercase_filler(120)
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])

    with torch.inference_mode():
        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=16,
            do_sample=False,
            past_key_values=cache,
            logits_processor=logits_processors,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    assert out_ids.shape[1] > prompt_len, "model.generate() produced zero new tokens"
    assert cache.physical_seq_length() <= 37, (
        f"HF generate physical KV exceeded 37: {cache.physical_seq_length()}"
    )
    print(
        f"  [OK] In-window HF model.generate() 100% exact parity ({int(vanilla_out.shape[1] - short_ids.shape[1])} tokens); "
        f"evicted run produced {out_ids.shape[1] - prompt_len} tokens at phys_kv={cache.physical_seq_length()} <= 37.",
        flush=True,
    )


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== sSAM Black-Box Verification Suite (device={device}) ===", flush=True)

    _check_a_blackbox_boundary()
    tokenizer = SyntheticSpaceTokenizer()
    model = _build_synthetic_model(device)
    _check_b_ring_cache_constant_memory(model, device)
    _check_c_rust_index_overhead()
    _check_d_recall_heal_and_copy_boundary(model, tokenizer, device)
    _check_e_speculative_decoding(model, tokenizer, device)
    _check_f_continuous_batching(model, tokenizer)
    _check_g_hf_generate_integration(model, tokenizer, device)

    print("\n[PASS] All 7 black-box verification checks (A-G) succeeded.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[FAIL] Verification suite failed: {exc}", file=sys.stderr, flush=True)
        raise
