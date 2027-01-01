"""Strictly prefix-causal checkpoint grids, reflection triggers, and Plan C KV feature helpers.

Eliminates the P0 future-length subsampling leak present in `select_checkpoint_positions`:
- Fixed-stride causal grid (`select_causal_checkpoint_positions`) depends ONLY on whether
  the current prefix length has reached `k * stride`, never on final trace length.
- Native reflection-cue detector (`detect_causal_reflection_positions`) scans strictly
  left-to-right over token prefixes with a fixed scan window and minimum spacing.
"""
from __future__ import annotations

import re
from typing import Callable, Sequence


NATIVE_REFLECTION_PATTERNS: tuple[str, ...] = (
    r"\bwait\b",
    r"\bhmm+\b",
    r"\blet me double[- ]?check\b",
    r"\balternatively\b",
    r"\bhold on\b",
    r"\blet'?s verify\b",
    r"\bdouble check\b",
    r"\bbut wait\b",
)


def select_causal_checkpoint_positions(
    total_thinking_tokens: int,
    stride: int = 256,
    *,
    min_pos: int | None = None,
) -> list[int]:
    """Return strictly prefix-causal fixed-stride checkpoint positions in [1, total_thinking_tokens].

    Invariant: for any L1 <= L2,
      select_causal_checkpoint_positions(L1, stride) ==
      [p for p in select_causal_checkpoint_positions(L2, stride) if p <= L1].
    """
    if stride < 1:
        raise ValueError("stride must be positive")
    if total_thinking_tokens < stride:
        return []
    start = stride if min_pos is None else max(stride, ((min_pos + stride - 1) // stride) * stride)
    if start > total_thinking_tokens:
        return []
    return list(range(start, total_thinking_tokens + 1, stride))


def detect_causal_reflection_positions(
    token_ids: Sequence[int],
    decode_fn: Callable[[Sequence[int]], str],
    *,
    min_pos: int = 256,
    min_spacing: int = 128,
    scan_step: int = 32,
    patterns: tuple[str, ...] = NATIVE_REFLECTION_PATTERNS,
) -> list[int]:
    """Detect natural reflection-transition anchors strictly causally from prefix token IDs.

    Scans prefix lengths `scan_step, 2*scan_step, ...` left-to-right. Only inspects
    `token_ids[:pos]` (never `len(token_ids)` or tokens at index >= `pos`).
    When a reflection cue appears in the newly scanned chunk and `pos >= min_pos` and
    `pos - last_hit >= min_spacing`, emits `pos`.
    """
    if scan_step < 1 or min_spacing < 1:
        raise ValueError("scan_step and min_spacing must be positive")
    regex = re.compile("|".join(patterns), flags=re.IGNORECASE)
    n = len(token_ids)
    hits: list[int] = []
    last_hit = -10**9
    prev_text = ""
    prev_pos = 0

    pos = scan_step
    while pos <= n:
        cur_text = decode_fn(token_ids[:pos])
        if cur_text.startswith(prev_text):
            delta = cur_text[len(prev_text) :]
        else:
            delta = decode_fn(token_ids[prev_pos:pos])
        if pos >= min_pos and (pos - last_hit) >= min_spacing and regex.search(delta):
            hits.append(pos)
            last_hit = pos
        prev_text = cur_text
        prev_pos = pos
        pos += scan_step
    return hits


def compute_plan_c_kv_signals_from_kv(
    key_states,
    value_states,
    checkpoint_positions: Sequence[int],
    *,
    kv_norm_window: int = 32,
    cache_block_size: int = 32,
    exclude_recent_blocks: int = 1,
    eps: float = 1e-9,
) -> list[dict[str, float]]:
    """Compute Plan C KV signals (relative K/V norms + historical block cosine max) from K/V only.

    Bit-compatible with `compute_exact_checkpoint_attn_signals` for all Plan C columns while
    omitting O(M*T) exact attention entropy computation. Strictly causal at every `pos`.
    """
    import torch

    with torch.no_grad():
        bsz, _n_kv, seq_len, _head_dim = key_states.shape
        if bsz != 1:
            raise ValueError("Expected batch size 1 for per-trace extraction")
        pos_list = [int(p) for p in checkpoint_positions]
        if not pos_list:
            return []
        if min(pos_list) < 0 or max(pos_list) >= seq_len:
            raise ValueError(f"Checkpoint positions {pos_list} out of range [0, {seq_len - 1}]")

        k_norms = key_states[0].float().norm(dim=-1).mean(dim=0)  # [T]
        v_norms = value_states[0].float().norm(dim=-1).mean(dim=0)  # [T]

        k_flat = key_states[0].float().permute(1, 0, 2).reshape(seq_len, -1)  # [T, H_kv*D]
        num_full_blocks = seq_len // cache_block_size
        block_vecs = None
        if num_full_blocks > 0:
            trimmed = k_flat[: num_full_blocks * cache_block_size].view(num_full_blocks, cache_block_size, -1)
            b_mean = trimmed.mean(dim=1)
            block_vecs = b_mean / b_mean.norm(dim=-1, keepdim=True).clamp_min(eps)

        results: list[dict[str, float]] = []
        for pos in pos_list:
            w_start = max(0, pos - kv_norm_window)
            k_cur = float(k_norms[pos].item())
            v_cur = float(v_norms[pos].item())
            if pos > w_start:
                k_ref = float(k_norms[w_start:pos].mean().item())
                v_ref = float(v_norms[w_start:pos].mean().item())
            else:
                k_ref, v_ref = k_cur, v_cur

            cur_start = max(0, pos - cache_block_size + 1)
            cur_vec = k_flat[cur_start : pos + 1].mean(dim=0)
            cur_vec = cur_vec / cur_vec.norm().clamp_min(eps)

            cur_block_idx = pos // cache_block_size
            eligible_end = cur_block_idx - exclude_recent_blocks
            if block_vecs is not None and eligible_end > 0:
                sims = torch.mv(block_vecs[:eligible_end], cur_vec)
                s_max = float(sims.max().clamp(-1.0, 1.0).item())
            else:
                s_max = 0.0

            results.append(
                {
                    "k_norm_mean": k_cur,
                    "v_norm_mean": v_cur,
                    "k_norm_rel": k_cur / (k_ref + eps),
                    "v_norm_rel": v_cur / (v_ref + eps),
                    "cache_sim_max": s_max,
                }
            )
        return results
