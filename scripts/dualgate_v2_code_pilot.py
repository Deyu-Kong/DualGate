#!/usr/bin/env python3
"""DualGate v2 Kill-Test 2: Same-Engine Online Code Pilot (MBPP + CRUXEval-O).

Runs true online closed-loop decoding in the EXACT same PyTorch/HF+SDPA engine (batch=1)
with per-problem interleaved method order comparing:
  1. Full CoT (strict thinking cap, natural </think> or forced closure)
  2. DualGate (strict causal 256-grid, Plan C Gate 1 + frozen math Gate 2 seed-42 read-only KV)
  3. DEER Serial (causal reflection trigger, 50-token code trial / 24-token CRUX trial,
     EXACT 24-layer GDN recurrent+conv state snapshot & restore on reject, zero-recompute
     prefix reuse on accept)

Simultaneously logs Gate-2 zero-shot probabilities at causal 256 checkpoints AND runs
isolated subprocess unit tests (MBPP) / output equivalence (CRUXEval-O) to measure:
  - pass@1 accuracy (paired vs Full and vs DEER),
  - real wall-clock latency breakdown (prefill, think, ch1, ch2, gdn_snapshot, trial_decode,
    gdn_restore, answer),
  - total token savings (including rejected DEER trials),
  - peak GPU VRAM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from state_inference.kv_probe.hybrid_active_probe import FrozenFullAttnKV, HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.causal_grid import NATIVE_REFLECTION_PATTERNS
from state_inference.thinking.parsing import default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ckpt-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001")
    p.add_argument("--probe-ckpt", default=None, help="Optional direct path to probe .pt (e.g. code_adapted_seed42_probe.pt)")
    p.add_argument("--kt1-probe-dir", required=True, help="Causal labels dir (for Gate 1 refit)")
    p.add_argument("--kt1-feat-dir", required=True, help="Causal features dir (for Gate 1 & Gate 2 calibration)")
    p.add_argument("--g1-train-split", default="train")
    p.add_argument("--g1-cal-split", default="calibration")
    p.add_argument("--logit-col", default="logit_s42")
    p.add_argument("--mbpp-jsonl", default="data/dualgate_v2/test_mbpp.jsonl")
    p.add_argument("--crux-jsonl", default="data/dualgate_v2/test_crux.jsonl")
    p.add_argument("--n-mbpp", type=int, default=30)
    p.add_argument("--n-crux", type=int, default=30)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--w", type=int, default=2)
    p.add_argument("--deer-tau", type=float, default=0.95)
    p.add_argument("--mbpp-trial-tokens", type=int, default=50)
    p.add_argument("--crux-trial-tokens", type=int, default=24)
    p.add_argument("--max-thinking-tokens", type=int, default=4096)
    p.add_argument("--max-answer-tokens-mbpp", type=int, default=1024)
    p.add_argument("--max-answer-tokens-crux", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))))


def fit_positive_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    return (slope, intercept) if slope > 0.0 else (1.0, 0.0)


def fit_causal_g1_and_g2(
    probe_dir: Path,
    feat_dir: Path,
    full_attn_layers: list[int],
    seed: int = 42,
    *,
    train_split: str = "train",
    cal_split: str = "calibration",
    logit_col: str | None = None,
) -> dict[str, Any]:
    """Fit Plan C Gate 1 strictly on causal 256-grid train/cal + Gate 2 Platt on calibration."""
    lg_key = logit_col or f"logit_s{seed}"
    cols = (
        [f"L{l}_{m}" for l in full_attn_layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
        + [f"L{l}_{m}" for l in full_attn_layers for m in ("depth_drift", "step_drift")]
        + [f"L{l}_cache_sim_max" for l in full_attn_layers]
    )

    def load_xy(split: str):
        lrows = load_jsonl(probe_dir / f"{split}_causal_labels.jsonl")
        frows = load_jsonl(feat_dir / f"{split}_causal_features.jsonl")
        fmap = {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): r for r in frows}
        xs, ys_stab, logits_g2, ys_corr = [], [], [], []
        for lr in lrows:
            for c in lr["checkpoints"]:
                if not c.get("is_grid_256"):
                    continue
                fr = fmap.get((lr["sample_id"], int(lr["trace_idx"]), int(c["thinking_token_pos"])))
                if fr is None or "y_stable_256" not in c:
                    continue
                xs.append([float(fr.get(col, 0.0)) for col in cols])
                ys_stab.append(int(c["y_stable_256"]))
                logits_g2.append(float(fr[lg_key]))
                ys_corr.append(int(c["y_ckpt_corr"]))
        return (
            np.nan_to_num(np.array(xs, dtype=np.float64)),
            np.array(ys_stab, dtype=np.int64),
            np.array(logits_g2, dtype=np.float64),
            np.array(ys_corr, dtype=np.int64),
        )

    x_tr, y_tr, _, _ = load_xy(train_split)
    x_cal, y_cal, lg_cal, yc_cal = load_xy(cal_split)

    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(scaler.transform(x_tr), y_tr)
    eps = 1e-6
    pr = np.clip(clf.predict_proba(scaler.transform(x_cal))[:, 1], eps, 1.0 - eps)
    g1_platt = fit_positive_platt(np.log(pr / (1.0 - pr)), y_cal)
    g2_platt = fit_positive_platt(lg_cal, yc_cal)
    return {"cols": cols, "scaler": scaler, "clf": clf, "g1_platt": g1_platt, "g2_platt": g2_platt}


def extract_kv_from_cache(past_kv: Any, full_attn_layers: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if hasattr(past_kv, "layers"):
        for l_idx in full_attn_layers:
            lc = past_kv.layers[l_idx]
            out[l_idx] = (lc.keys.detach(), lc.values.detach())
        return out
    for l_idx in full_attn_layers:
        out[l_idx] = (past_kv.key_cache[l_idx].detach(), past_kv.value_cache[l_idx].detach())
    return out


def snapshot_hybrid_cache(past_kv: Any, full_attn_layers: set[int]) -> dict[str, Any]:
    """Snapshot mutable 24-layer GDN conv/recurrent states + 8-layer KV sequence lengths."""
    gdn_states: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    kv_lens: dict[int, int] = {}
    for l_idx, lc in enumerate(past_kv.layers):
        if l_idx in full_attn_layers:
            kv_lens[l_idx] = int(lc.keys.shape[2]) if lc.keys is not None else 0
        else:
            cs = getattr(lc, "conv_states", None)
            rs = getattr(lc, "recurrent_states", None)
            gdn_states[l_idx] = (
                cs.detach().clone() if cs is not None else None,
                rs.detach().clone() if rs is not None else None,
            )
    return {"gdn_states": gdn_states, "kv_lens": kv_lens}


def restore_hybrid_cache(past_kv: Any, snap: dict[str, Any], full_attn_layers: set[int]) -> None:
    """Restore 24-layer GDN conv/recurrent states and truncate 8-layer KV caches to pre-trial length."""
    gdn_states = snap["gdn_states"]
    kv_lens = snap["kv_lens"]
    for l_idx, lc in enumerate(past_kv.layers):
        if l_idx in full_attn_layers:
            orig_len = kv_lens[l_idx]
            if lc.keys is not None and lc.keys.shape[2] > orig_len:
                lc.keys = lc.keys[:, :, :orig_len, :].contiguous()
                lc.values = lc.values[:, :, :orig_len, :].contiguous()
        else:
            cs, rs = gdn_states[l_idx]
            if cs is not None:
                lc.conv_states.copy_(cs)
            if rs is not None:
                lc.recurrent_states.copy_(rs)


def compute_online_ch1_features(
    kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
    depth_drift: dict[int, float],
    step_drift: dict[int, float],
    full_attn_layers: list[int],
) -> dict[str, float]:
    eps = 1e-9
    feats: dict[str, float] = {}
    for l_idx in full_attn_layers:
        key_states, value_states = kv_by_layer[l_idx]
        seq_len = int(key_states.shape[2])
        pos = seq_len - 1
        w_start = max(0, pos - 32)
        k_win = key_states[0, :, w_start : pos + 1, :].float().norm(dim=-1).mean(dim=0)
        v_win = value_states[0, :, w_start : pos + 1, :].float().norm(dim=-1).mean(dim=0)
        k_cur = float(k_win[-1].item())
        v_cur = float(v_win[-1].item())
        k_ref = float(k_win[:-1].mean().item()) if len(k_win) > 1 else k_cur
        v_ref = float(v_win[:-1].mean().item()) if len(v_win) > 1 else v_cur

        k_flat = key_states[0].float().permute(1, 0, 2).reshape(seq_len, -1)
        cur_start = max(0, pos - 31)
        cur_vec = k_flat[cur_start : pos + 1].mean(dim=0)
        cur_vec = cur_vec / cur_vec.norm().clamp_min(eps)
        eligible_end = (pos // 32) - 1
        if eligible_end > 0:
            trimmed = k_flat[: eligible_end * 32].view(eligible_end, 32, -1)
            b_mean = trimmed.mean(dim=1)
            b_mean = b_mean / b_mean.norm(dim=-1, keepdim=True).clamp_min(eps)
            s_max = float(torch.mv(b_mean, cur_vec).max().clamp(-1.0, 1.0).item())
        else:
            s_max = 0.0

        feats[f"L{l_idx}_k_norm_mean"] = k_cur
        feats[f"L{l_idx}_v_norm_mean"] = v_cur
        feats[f"L{l_idx}_k_norm_rel"] = k_cur / (k_ref + eps)
        feats[f"L{l_idx}_v_norm_rel"] = v_cur / (v_ref + eps)
        feats[f"L{l_idx}_cache_sim_max"] = s_max
        feats[f"L{l_idx}_depth_drift"] = float(depth_drift.get(l_idx, 0.0))
        feats[f"L{l_idx}_step_drift"] = float(step_drift.get(l_idx, 0.0))
    return feats


class LiveDriftTracker:
    def __init__(self, layers: Any, full_attn_layers: list[int]):
        self.layers = layers
        self.full_attn_layers = list(full_attn_layers)
        self.enabled = False
        self.last_depth_drift: dict[int, float] = {}
        self.seg_sum: dict[int, torch.Tensor | None] = {l: None for l in self.full_attn_layers}
        self.seg_count: dict[int, int] = {l: 0 for l in self.full_attn_layers}
        self.prev_seg_mean: dict[int, torch.Tensor | None] = {l: None for l in self.full_attn_layers}
        self._hooks: list[Any] = []

    def reset(self) -> None:
        self.last_depth_drift = {}
        self.seg_sum = {l: None for l in self.full_attn_layers}
        self.seg_count = {l: 0 for l in self.full_attn_layers}
        self.prev_seg_mean = {l: None for l in self.full_attn_layers}

    def snapshot_and_roll(self) -> tuple[dict[int, float], dict[int, float]]:
        step_drift: dict[int, float] = {}
        for l_idx in self.full_attn_layers:
            cnt = self.seg_count[l_idx]
            ssum = self.seg_sum[l_idx]
            if cnt > 0 and ssum is not None:
                cur_mean = ssum / float(cnt)
                if self.prev_seg_mean[l_idx] is not None:
                    c = F.cosine_similarity(cur_mean.unsqueeze(0), self.prev_seg_mean[l_idx].unsqueeze(0), dim=-1, eps=1e-9)
                    step_drift[l_idx] = float(1.0 - c.clamp(-1.0, 1.0).item())
                else:
                    step_drift[l_idx] = 0.0
                self.prev_seg_mean[l_idx] = cur_mean
                self.seg_sum[l_idx] = None
                self.seg_count[l_idx] = 0
            else:
                step_drift[l_idx] = 0.0
        return dict(self.last_depth_drift), step_drift

    def __enter__(self) -> "LiveDriftTracker":
        def make_hook(l_idx: int):
            def hook(_mod, inputs, output):
                if not self.enabled:
                    return
                with torch.no_grad():
                    h_in = inputs[0] if isinstance(inputs, tuple) else inputs
                    h_out = output[0] if isinstance(output, tuple) else output
                    in_last = h_in[0, -1, :].float()
                    out_last = h_out[0, -1, :].float()
                    cos_d = F.cosine_similarity(out_last.unsqueeze(0), in_last.unsqueeze(0), dim=-1, eps=1e-9)
                    self.last_depth_drift[l_idx] = float(1.0 - cos_d.clamp(-1.0, 1.0).item())
                    csum = h_out[0].float().sum(dim=0)
                    self.seg_sum[l_idx] = csum if self.seg_sum[l_idx] is None else (self.seg_sum[l_idx] + csum)
                    self.seg_count[l_idx] += int(h_out.shape[1])
            return hook

        for l_idx in self.full_attn_layers:
            self._hooks.append(self.layers[l_idx].register_forward_hook(make_hook(l_idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def sample_next_token(
    logits_1d: torch.Tensor,
    gen: torch.Generator,
    seen_tokens: set[int],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    presence_penalty: float,
) -> int:
    logits = logits_1d.float().clone()
    if presence_penalty > 0.0 and seen_tokens:
        idx_t = torch.tensor(list(seen_tokens), dtype=torch.long, device=logits.device)
        logits[idx_t] -= float(presence_penalty)
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    logits = logits / float(temperature)
    if top_k > 0 and top_k < logits.shape[-1]:
        vals, idxs = torch.topk(logits, top_k)
        probs = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill(cum - probs > top_p, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        return int(idxs[pick].item())
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


def build_code_prompt(tokenizer, rec: dict, task: str) -> str:
    if task == "mbpp":
        # Provide first public test example so function signature/name is unambiguous, hide formal tests
        pub_example = rec["test_list"][0] if rec.get("test_list") else ""
        user_msg = (
            f"Write a Python function to solve the following task. "
            f"Match the function name and signature shown in the example test.\n"
            f"Provide your final implementation inside a ```python code block.\n\n"
            f"Task: {rec['question']}\n\nExample test:\n{pub_example}"
        )
    else:
        user_msg = (
            f"{rec['question']}\n\n"
            f"Reason carefully, then give ONLY the exact Python output literal inside a ```output code block."
        )
    messages = [{"role": "user", "content": user_msg}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def grade_mbpp(answer_text: str, rec: dict) -> tuple[bool, str]:
    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE)
    code = fences[-1].strip() if fences else answer_text.strip()
    prog = (rec.get("test_setup_code") or "") + "\n" + code + "\n" + "\n".join(rec["test_list"]) + "\n"
    try:
        proc = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=3.0)
        if proc.returncode == 0:
            return True, "pass"
        return False, (proc.stderr.splitlines()[-1] if proc.stderr else "assertion_fail")[:120]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"err:{type(e).__name__}"


def grade_crux(answer_text: str, rec: dict) -> tuple[bool, str]:
    fences = re.findall(r"```(?:output|python)?\s*\n(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE)
    cand = fences[-1].strip() if fences else answer_text.strip().splitlines()[-1].strip() if answer_text.strip() else ""
    ref = rec["reference_answer"].strip()
    if cand == ref:
        return True, "exact"
    prog = f"a = ({cand})\nb = ({ref})\nassert a == b and type(a) == type(b)\n"
    try:
        proc = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=2.0)
        if proc.returncode == 0:
            return True, "equiv"
        return False, "mismatch"
    except Exception:
        return False, "parse_fail"


@torch.no_grad()
def run_one_episode(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    tracker: LiveDriftTracker,
    g_models: dict[str, Any],
    prompt_text: str,
    task: str,
    method: str,  # "full" | "dualgate" | "deer_serial"
    args: argparse.Namespace,
    item_seed: int,
) -> dict[str, Any]:
    full_attn_layers = list(probe.full_attn_layers)
    full_attn_set = set(full_attn_layers)
    _, end_tag = default_thinking_tags("qwen3")
    end_think_ids = tokenizer.encode(end_tag, add_special_tokens=False)
    end_think_tok = end_think_ids[0] if len(end_think_ids) == 1 else None
    inject_close_ids = tokenizer.encode(f"\n{end_tag}\n", add_special_tokens=False)
    trial_prefix_ids = (
        tokenizer.encode(f"\n{end_tag}\n```python\n", add_special_tokens=False)
        if task == "mbpp"
        else tokenizer.encode(f"\n{end_tag}\n```output\n", add_special_tokens=False)
    )
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    max_ans = args.max_answer_tokens_mbpp if task == "mbpp" else args.max_answer_tokens_crux
    trial_budget = args.mbpp_trial_tokens if task == "mbpp" else args.crux_trial_tokens
    refl_regex = re.compile("|".join(NATIVE_REFLECTION_PATTERNS), flags=re.IGNORECASE)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    gen = torch.Generator(device="cuda:0").manual_seed(item_seed)
    seen_tokens: set[int] = set()

    tracker.reset()
    tracker.enabled = (method == "dualgate")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # Prefill
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    out = model(input_ids=inp, use_cache=True)
    past_kv = out.past_key_values
    next_logits = out.logits[0, -1, :]
    torch.cuda.synchronize()
    t_prefill_ms = (time.perf_counter() - t_start) * 1000.0

    think_ids: list[int] = []
    ans_ids: list[int] = []
    stop_reason = "natural_end_think"
    ch1_ms = 0.0
    ch2_ms = 0.0
    gdn_snap_ms = 0.0
    trial_dec_ms = 0.0
    gdn_restore_ms = 0.0
    verify_calls = 0
    rej_trial_tokens = 0
    accepted_trial_prefix_ids: list[int] = []
    accepted_trial_text_prefix = ""
    ckpt_logs: list[dict] = []

    n_hit = 0
    last_refl_pos = -10**9
    prev_scan_text = ""
    prev_scan_pos = 0

    t_think0 = time.perf_counter()
    in_think = True

    for step in range(1, args.max_thinking_tokens + 1):
        tok = sample_next_token(
            next_logits,
            gen,
            seen_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
        )
        seen_tokens.add(tok)
        if tok in eos_ids:
            stop_reason = "eos_in_think"
            in_think = False
            break
        if end_think_tok is not None and tok == end_think_tok:
            # Advance cache with </think>
            out = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1, :]
            stop_reason = "natural_end_think"
            in_think = False
            break

        think_ids.append(tok)
        out = model(
            input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :]

        # --- DualGate causal 256-grid check ---
        if method == "dualgate" and (step % args.stride == 0):
            tc1 = time.perf_counter()
            d_drift, s_drift = tracker.snapshot_and_roll()
            kv_ro = extract_kv_from_cache(past_kv, full_attn_layers)
            feats = compute_online_ch1_features(kv_ro, d_drift, s_drift, full_attn_layers)
            x_vec = np.array([[feats.get(c, 0.0) for c in g_models["cols"]]], dtype=np.float64)
            x_vec = np.nan_to_num(x_vec)
            pr = float(np.clip(g_models["clf"].predict_proba(g_models["scaler"].transform(x_vec))[0, 1], 1e-6, 1.0 - 1e-6))
            sl1, ic1 = g_models["g1_platt"]
            p_ch1 = sigmoid_scalar(sl1 * math.log(pr / (1.0 - pr)) + ic1)
            ch1_ms += (time.perf_counter() - tc1) * 1000.0

            n_hit = (n_hit + 1) if (p_ch1 >= args.tau1) else 0
            p_ch2 = None
            if step >= args.stride and n_hit >= args.w:
                verify_calls += 1
                tracker.enabled = False
                torch.cuda.synchronize()
                tc2 = time.perf_counter()
                cur_len = int(kv_ro[full_attn_layers[0]][0].shape[2])
                fkv = FrozenFullAttnKV(kv_by_layer=kv_ro, seq_len=cur_len)
                u_logit = float(probe.forward_from_kv(fkv, [cur_len])[0].item())
                torch.cuda.synchronize()
                ch2_ms += (time.perf_counter() - tc2) * 1000.0
                tracker.enabled = True
                sl2, ic2 = g_models["g2_platt"]
                p_ch2 = sigmoid_scalar(sl2 * u_logit + ic2)
                ckpt_logs.append({"pos": step, "p_ch1": round(p_ch1, 4), "p_ch2": round(p_ch2, 4)})
                if math.isfinite(p_ch2) and p_ch2 >= args.tau2:
                    stop_reason = "dualgate_early_stop"
                    break
                else:
                    n_hit = 0
            else:
                ckpt_logs.append({"pos": step, "p_ch1": round(p_ch1, 4), "p_ch2": None})

        # --- DEER Serial with REAL 24-layer GDN state snapshot & restore ---
        if method == "deer_serial" and (step % 32 == 0):
            cur_text = tokenizer.decode(think_ids, skip_special_tokens=False)
            delta = cur_text[len(prev_scan_text) :] if cur_text.startswith(prev_scan_text) else tokenizer.decode(think_ids[prev_scan_pos:], skip_special_tokens=False)
            prev_scan_text = cur_text
            prev_scan_pos = step
            if step >= 256 and (step - last_refl_pos) >= 128 and refl_regex.search(delta):
                last_refl_pos = step
                verify_calls += 1

                # 1. Snapshot 24-layer GDN recurrent+conv states & KV lengths
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                snap = snapshot_hybrid_cache(past_kv, full_attn_set)
                saved_logits = next_logits.detach().clone()
                torch.cuda.synchronize()
                gdn_snap_ms += (time.perf_counter() - ts0) * 1000.0

                # 2. Run greedy trial decoding (up to trial_budget tokens)
                tt0 = time.perf_counter()
                t_out = model(
                    input_ids=torch.tensor([trial_prefix_ids], dtype=torch.long, device="cuda:0"),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = t_out.past_key_values
                t_logits = t_out.logits[0, -1, :]
                trial_lps: list[float] = []
                trial_gen_ids: list[int] = []
                trial_finished = False
                for _ in range(trial_budget):
                    lp_all = F.log_softmax(t_logits.float(), dim=-1)
                    t_tok = int(lp_all.argmax(dim=-1).item())
                    t_lp = float(lp_all[t_tok].item())
                    if t_tok in eos_ids:
                        trial_finished = True
                        break
                    trial_gen_ids.append(t_tok)
                    trial_lps.append(t_lp)
                    # Stop CRUX trial on closing fence or newline after content
                    t_dec = tokenizer.decode(trial_gen_ids, skip_special_tokens=False)
                    if "```" in t_dec:
                        trial_finished = True
                        break
                    t_out = model(
                        input_ids=torch.tensor([[t_tok]], dtype=torch.long, device="cuda:0"),
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = t_out.past_key_values
                    t_logits = t_out.logits[0, -1, :]
                torch.cuda.synchronize()
                trial_dec_ms += (time.perf_counter() - tt0) * 1000.0

                conf = float(math.exp(sum(trial_lps) / len(trial_lps))) if trial_lps else 0.0
                ckpt_logs.append({"pos": step, "trial_conf": round(conf, 4), "trial_tokens": len(trial_gen_ids)})

                if conf >= args.deer_tau:
                    # Accept! Reuse already-computed trial prefix & cache (zero recompute!)
                    stop_reason = "deer_early_stop"
                    accepted_trial_prefix_ids = list(trial_gen_ids)
                    accepted_trial_text_prefix = "```python\n" if task == "mbpp" else "```output\n"
                    next_logits = t_logits
                    in_think = False
                    if trial_finished:
                        # Already finished answer during trial
                        ans_ids = list(trial_gen_ids)
                        max_ans = 0
                    break
                else:
                    # Reject! Restore 24-layer GDN states + truncate 8-layer KV cache
                    rej_trial_tokens += len(trial_prefix_ids) + len(trial_gen_ids)
                    torch.cuda.synchronize()
                    tr0 = time.perf_counter()
                    restore_hybrid_cache(past_kv, snap, full_attn_set)
                    next_logits = saved_logits
                    torch.cuda.synchronize()
                    gdn_restore_ms += (time.perf_counter() - tr0) * 1000.0
                    del snap, saved_logits
    else:
        stop_reason = "budget_stop"

    torch.cuda.synchronize()
    t_think_ms = (time.perf_counter() - t_think0) * 1000.0
    tracker.enabled = False

    # Answer generation phase
    t_ans0 = time.perf_counter()
    if stop_reason in ("dualgate_early_stop", "budget_stop"):
        out = model(
            input_ids=torch.tensor([inject_close_ids], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :]

    if stop_reason != "eos_in_think":
        if accepted_trial_prefix_ids:
            ans_ids = list(accepted_trial_prefix_ids)
        rem_ans = max(0, max_ans - len(ans_ids))
        for _ in range(rem_ans):
            # Greedy / low-temp clean answer decoding after </think>
            a_tok = int(next_logits.argmax(dim=-1).item())
            if a_tok in eos_ids:
                break
            ans_ids.append(a_tok)
            out = model(
                input_ids=torch.tensor([[a_tok]], dtype=torch.long, device="cuda:0"),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1, :]

    torch.cuda.synchronize()
    t_ans_ms = (time.perf_counter() - t_ans0) * 1000.0
    t_total_ms = (time.perf_counter() - t_start) * 1000.0
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    ans_text = accepted_trial_text_prefix + tokenizer.decode(ans_ids, skip_special_tokens=True)
    del past_kv, out
    torch.cuda.empty_cache()

    return {
        "method": method,
        "stop_reason": stop_reason,
        "thinking_tokens": len(think_ids),
        "answer_tokens": len(ans_ids),
        "rejected_trial_tokens": rej_trial_tokens,
        "total_tokens": len(think_ids) + len(ans_ids) + rej_trial_tokens,
        "verify_calls": verify_calls,
        "t_total_ms": round(t_total_ms, 2),
        "t_prefill_ms": round(t_prefill_ms, 2),
        "t_think_ms": round(t_think_ms, 2),
        "t_ans_ms": round(t_ans_ms, 2),
        "ch1_ms": round(ch1_ms, 2),
        "ch2_ms": round(ch2_ms, 2),
        "gdn_snap_ms": round(gdn_snap_ms, 2),
        "trial_dec_ms": round(trial_dec_ms, 2),
        "gdn_restore_ms": round(gdn_restore_ms, 2),
        "peak_vram_mb": round(peak_mem_mb, 1),
        "answer_text": ans_text,
        "ckpt_logs": ckpt_logs,
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=(0, 1, 2, 3),
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "trust_remote_code": False}
    if getattr(cfg, "model_type", "") in ("qwen3_5", "gemma4"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model = model.to("cuda:0")
    model.eval()

    probe = HybridActiveKVProbe(model, rank=8, alpha=16.0, head_dims=(128, 64))
    probe.eval()
    ckpt_path = Path(args.probe_ckpt) if args.probe_ckpt else (Path(args.ckpt_dir) / f"seed_{args.seed}_probe.pt")
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(st)

    g_models = fit_causal_g1_and_g2(
        Path(args.kt1_probe_dir),
        Path(args.kt1_feat_dir),
        list(probe.full_attn_layers),
        seed=args.seed,
        train_split=args.g1_train_split,
        cal_split=args.g1_cal_split,
        logit_col=args.logit_col,
    )

    rng = random.Random(args.seed)
    mbpp_all = load_jsonl(Path(args.mbpp_jsonl))
    crux_all = load_jsonl(Path(args.crux_jsonl))
    mbpp_items = rng.sample(mbpp_all, min(args.n_mbpp, len(mbpp_all)))
    crux_items = rng.sample(crux_all, min(args.n_crux, len(crux_all)))

    # Warmup (non-test prompt)
    with LiveDriftTracker(probe.layers, probe.full_attn_layers) as tracker:
        _ = model(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long, device="cuda:0"), use_cache=True)
        torch.cuda.synchronize()

        all_summary: dict[str, Any] = {}
        for task, items in (("mbpp", mbpp_items), ("crux", crux_items)):
            out_jsonl = run_dir / f"{task}_pilot_episodes.jsonl"
            per_method: dict[str, list[dict]] = {"full": [], "dualgate": [], "deer_serial": []}

            with out_jsonl.open("w", encoding="utf-8") as fh:
                for idx, rec in enumerate(items):
                    prompt_text = build_code_prompt(tokenizer, rec, task)
                    methods = ["full", "dualgate", "deer_serial"]
                    rng.shuffle(methods)  # Interleaved per-problem order to avoid thermal/cache order bias
                    item_seed = args.seed * 10000 + idx
                    for m in methods:
                        ep = run_one_episode(model, tokenizer, probe, tracker, g_models, prompt_text, task, m, args, item_seed)
                        ok, grade_msg = grade_mbpp(ep["answer_text"], rec) if task == "mbpp" else grade_crux(ep["answer_text"], rec)
                        ep["sample_id"] = rec["sample_id"]
                        ep["task"] = task
                        ep["passed"] = bool(ok)
                        ep["grade_msg"] = grade_msg
                        per_method[m].append(ep)
                        fh.write(json.dumps({k: v for k, v in ep.items() if k != "answer_text"}) + "\n")
                        fh.flush()

                    if (idx + 1) % 5 == 0 or (idx + 1) == len(items):
                        print(f"[Code Pilot {task}] {idx+1}/{len(items)} done", flush=True)

            # Aggregate summary
            task_sum: dict[str, Any] = {}
            full_time_sum = sum(x["t_total_ms"] for x in per_method["full"])
            full_tok_sum = sum(x["total_tokens"] for x in per_method["full"])
            deer_time_sum = sum(x["t_total_ms"] for x in per_method["deer_serial"])
            dg_time_sum = sum(x["t_total_ms"] for x in per_method["dualgate"])
            for m, eps in per_method.items():
                t_sum_ms = sum(x["t_total_ms"] for x in eps)
                t_sum_s = max(t_sum_ms / 1000.0, 1e-6)
                tok_sum = sum(x["total_tokens"] for x in eps)
                useful_tok_sum = sum(x["thinking_tokens"] + x["answer_tokens"] for x in eps)
                decode_ms_sum = sum(x["t_think_ms"] + x["t_ans_ms"] for x in eps)
                wall_s_list = [x["t_total_ms"] / 1000.0 for x in eps]
                task_sum[m] = {
                    "n": len(eps),
                    "pass_at_1_pct": round(float(np.mean([x["passed"] for x in eps]) * 100.0), 2),
                    "mean_total_tokens": round(float(np.mean([x["total_tokens"] for x in eps])), 1),
                    "token_save_vs_full_pct": round((1.0 - tok_sum / max(full_tok_sum, 1.0)) * 100.0, 2),
                    "mean_rej_trial_tokens": round(float(np.mean([x["rejected_trial_tokens"] for x in eps])), 1),
                    "mean_verify_calls": round(float(np.mean([x["verify_calls"] for x in eps])), 2),
                    "total_wall_s": round(t_sum_s, 2),
                    "mean_total_s": round(float(np.mean(wall_s_list)), 2),
                    "p50_total_s": round(float(np.percentile(wall_s_list, 50)), 2),
                    "p95_total_s": round(float(np.percentile(wall_s_list, 95)), 2),
                    "speedup_vs_full": round(full_time_sum / max(t_sum_ms, 1.0), 3),
                    "gen_throughput_tok_per_s": round(tok_sum / t_sum_s, 2),
                    "useful_throughput_tok_per_s": round(useful_tok_sum / t_sum_s, 2),
                    "decode_tpot_ms": round(decode_ms_sum / max(tok_sum, 1), 2),
                    "req_throughput_per_min": round(len(eps) * 60.0 / t_sum_s, 2),
                    "mean_prefill_ms": round(float(np.mean([x["t_prefill_ms"] for x in eps])), 2),
                    "mean_think_ms": round(float(np.mean([x["t_think_ms"] for x in eps])), 2),
                    "mean_ans_ms": round(float(np.mean([x["t_ans_ms"] for x in eps])), 2),
                    "mean_gdn_snap_restore_ms": round(float(np.mean([x["gdn_snap_ms"] + x["gdn_restore_ms"] for x in eps])), 2),
                    "mean_trial_dec_ms": round(float(np.mean([x["trial_dec_ms"] for x in eps])), 2),
                    "mean_ch1_ch2_ms": round(float(np.mean([x["ch1_ms"] + x["ch2_ms"] for x in eps])), 2),
                    "max_peak_vram_mb": round(max(x["peak_vram_mb"] for x in eps), 1),
                }
            task_sum["speedup_dualgate_over_deer"] = round(deer_time_sum / max(dg_time_sum, 1.0), 3)
            all_summary[task] = task_sum
            print(f"\n=== CODE PILOT SUMMARY ({task}) ===\n{json.dumps(task_sum, indent=2)}", flush=True)

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "summary": all_summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL DONE -> {run_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
