#!/usr/bin/env python3
"""DualGate v4 Expanded Same-Engine Math Live Timing Benchmark (P1-1).

Fixes two critical implementation issues found during v4 audit of v2 live timing:
  1. Single-token suffix injection (`seq_len == 1`): Qwen3.5 GDN layers reset
     recurrent_state to None whenever `seq_len > 1`. Feeding injected suffixes
     one token at a time preserves exact 24-layer GDN state for DEER trials,
     DualGate early stops, and budget-cap closures.
  2. `max_answer_tokens = 1024` (matching offline evaluation) so natural `</think>`
     answers are never truncated before `\\boxed{...}`.

Evaluates 6 methods interleaved in randomized per-problem order on the exact same
PyTorch/HF+SDPA engine:
  - full           : Full CoT (4096 think cap + forced closure)
  - deer_095       : DEER serial (tau=0.95, native reflection cues + real 24L GDN snapshot/restore)
  - deer_099       : DEER serial (tau=0.99, native reflection cues + real 24L GDN snapshot/restore)
  - otv_every      : OTV* Hybrid-Adapted Every (same seed-42 read-only KV probe, every 256 tok)
  - periodic_1024  : Periodic-1024 (same seed-42 read-only KV probe, every 1024 tok)
  - dualgate       : DualGate (Gate 1 Plan C w=2 tau1=0.70 + same seed-42 Gate 2 tau2=0.85)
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
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from state_inference.kv_probe.hybrid_active_probe import FrozenFullAttnKV, HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.thinking.causal_grid import NATIVE_REFLECTION_PATTERNS
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags, extract_math_answer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dualgate_v2_code_pilot import (  # noqa: E402
    LiveDriftTracker,
    compute_online_ch1_features,
    extract_kv_from_cache,
    fit_causal_g1_and_g2,
    restore_hybrid_cache,
    sample_next_token,
    sigmoid_scalar,
    snapshot_hybrid_cache,
)

MATH_SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. "
    "Reason step by step, and present your final answer inside \\boxed{...}."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ckpt-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001")
    p.add_argument("--kt1-probe-dir", default="results/runs/dualgate-v2/kt1-causal-probe-vllm-001")
    p.add_argument("--kt1-feat-dir", default="results/runs/dualgate-v2/kt1-features-ch2-001")
    p.add_argument("--gsm8k-jsonl", default="data/ch3/test_gsm8k.jsonl")
    p.add_argument("--math500-jsonl", default="data/ch3/test_math500.jsonl")
    p.add_argument("--tasks", nargs="+", default=["gsm8k", "math500"], choices=("gsm8k", "math500"))
    p.add_argument("--n-gsm8k", type=int, default=20)
    p.add_argument("--n-math500", type=int, default=20)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--w", type=int, default=2)
    p.add_argument("--trial-max-tokens", type=int, default=24)
    p.add_argument("--max-thinking-tokens", type=int, default=4096)
    p.add_argument("--max-answer-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Reuse already-completed (sample_id, method) episodes in output jsonl")
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_math_prompt(tokenizer, rec: dict) -> str:
    messages = [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Solve the following math problem step by step and put your final answer inside \\boxed{{}}.\n\nProblem:\n{rec['question']}",
        },
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_boxed_prefix_and_end(text: str) -> tuple[str | None, bool]:
    depth = 1
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                cand = text[:i].strip()
                return (cand if cand else None), True
    return extract_math_answer(text), False


@torch.no_grad()
def feed_tokens_seq1(model: Any, tok_ids: list[int], past_kv: Any) -> tuple[Any, torch.Tensor]:
    """Feed suffix tokens one at a time (`seq_len == 1`) so Qwen3.5 GDN layers keep recurrent state."""
    out = None
    for tok in tok_ids:
        out = model(
            input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
    assert out is not None
    return past_kv, out.logits[0, -1, :]


def paired_ratio_bootstrap(num_vals: list[float], den_vals: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    a = np.array(num_vals, dtype=np.float64)
    b = np.array(den_vals, dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = a[idx].sum(axis=1) / np.maximum(b[idx].sum(axis=1), 1e-9)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def paired_diff_bootstrap(a_vals: list[float], b_vals: list[float], scale: float = 100.0, n_boot: int = 10000, seed: int = 42) -> list[float]:
    a = np.array(a_vals, dtype=np.float64)
    b = np.array(b_vals, dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * scale
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


@torch.no_grad()
def run_math_episode(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    tracker: LiveDriftTracker,
    g_models: dict[str, Any],
    prompt_text: str,
    method: str,
    args: argparse.Namespace,
    item_seed: int,
) -> dict[str, Any]:
    full_attn_layers = list(probe.full_attn_layers)
    full_attn_set = set(full_attn_layers)
    _, end_tag = default_thinking_tags("qwen3")
    end_think_ids = tokenizer.encode(end_tag, add_special_tokens=False)
    end_think_tok = end_think_ids[0] if len(end_think_ids) == 1 else None
    inject_close_ids = tokenizer.encode(f"\n{end_tag}\nTherefore, the final answer is \\boxed{{", add_special_tokens=False)
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    refl_regex = re.compile("|".join(NATIVE_REFLECTION_PATTERNS), flags=re.IGNORECASE)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    gen = torch.Generator(device="cuda:0").manual_seed(item_seed)
    seen_tokens: set[int] = set()

    tracker.reset()
    tracker.enabled = (method == "dualgate")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.perf_counter()

    out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0"), use_cache=True)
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
    used_boxed_prefix = False
    accepted_trial_ids: list[int] = []
    deer_confs: list[float] = []

    n_hit = 0
    last_refl_pos = -10**9
    prev_scan_text = ""
    prev_scan_pos = 0
    deer_tau = 0.95 if method == "deer_095" else (0.99 if method == "deer_099" else None)

    t_think0 = time.perf_counter()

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
            break
        if end_think_tok is not None and tok == end_think_tok:
            out = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1, :]
            stop_reason = "natural_end_think"
            break

        think_ids.append(tok)
        out = model(
            input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :]

        # --- KV Probe family (DualGate, OTV* Every, Periodic-1024) ---
        if method in ("dualgate", "otv_every", "periodic_1024") and (step % args.stride == 0):
            run_g2 = (method == "otv_every") or (method == "periodic_1024" and (step % 1024 == 0))
            kv_ro = extract_kv_from_cache(past_kv, full_attn_layers) if (method == "dualgate" or run_g2) else None
            if method == "dualgate":
                tc1 = time.perf_counter()
                d_drift, s_drift = tracker.snapshot_and_roll()
                feats = compute_online_ch1_features(kv_ro, d_drift, s_drift, full_attn_layers)
                x_vec = np.nan_to_num(np.array([[feats.get(c, 0.0) for c in g_models["cols"]]], dtype=np.float64))
                pr = float(np.clip(g_models["clf"].predict_proba(g_models["scaler"].transform(x_vec))[0, 1], 1e-6, 1.0 - 1e-6))
                sl1, ic1 = g_models["g1_platt"]
                p_ch1 = sigmoid_scalar(sl1 * math.log(pr / (1.0 - pr)) + ic1)
                ch1_ms += (time.perf_counter() - tc1) * 1000.0
                n_hit = (n_hit + 1) if (p_ch1 >= args.tau1) else 0
                run_g2 = (step >= args.stride and n_hit >= args.w)

            if run_g2:
                verify_calls += 1
                tracker.enabled = False
                torch.cuda.synchronize()
                tc2 = time.perf_counter()
                cur_len = int(kv_ro[full_attn_layers[0]][0].shape[2])
                fkv = FrozenFullAttnKV(kv_by_layer=kv_ro, seq_len=cur_len)
                u_logit = float(probe.forward_from_kv(fkv, [cur_len])[0].item())
                torch.cuda.synchronize()
                ch2_ms += (time.perf_counter() - tc2) * 1000.0
                if method == "dualgate":
                    tracker.enabled = True
                sl2, ic2 = g_models["g2_platt"]
                p_ch2 = sigmoid_scalar(sl2 * u_logit + ic2)
                if math.isfinite(p_ch2) and p_ch2 >= args.tau2:
                    stop_reason = f"{method}_early_stop"
                    break
                else:
                    n_hit = 0

        # --- DEER Serial (0.95 or 0.99) with FIXED seq_len==1 injection + real 24L GDN snapshot/restore ---
        if deer_tau is not None and (step % 32 == 0):
            cur_text = tokenizer.decode(think_ids, skip_special_tokens=False)
            delta = cur_text[len(prev_scan_text) :] if cur_text.startswith(prev_scan_text) else tokenizer.decode(think_ids[prev_scan_pos:], skip_special_tokens=False)
            prev_scan_text = cur_text
            prev_scan_pos = step
            if step >= 256 and (step - last_refl_pos) >= 128 and refl_regex.search(delta):
                last_refl_pos = step
                verify_calls += 1

                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                snap = snapshot_hybrid_cache(past_kv, full_attn_set)
                saved_logits = next_logits.detach().clone()
                torch.cuda.synchronize()
                gdn_snap_ms += (time.perf_counter() - ts0) * 1000.0

                tt0 = time.perf_counter()
                past_kv, t_logits = feed_tokens_seq1(model, inject_close_ids, past_kv)
                trial_lps: list[float] = []
                trial_ids: list[int] = []
                closed_brace = False
                for _ in range(args.trial_max_tokens):
                    lp_all = F.log_softmax(t_logits.float(), dim=-1)
                    t_tok = int(lp_all.argmax(dim=-1).item())
                    t_lp = float(lp_all[t_tok].item())
                    if t_tok in eos_ids:
                        closed_brace = True
                        break
                    trial_ids.append(t_tok)
                    trial_lps.append(t_lp)
                    t_txt = tokenizer.decode(trial_ids, skip_special_tokens=False)
                    _, got_brace = extract_boxed_prefix_and_end(t_txt)
                    if got_brace or "\n" in t_txt:
                        closed_brace = True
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
                deer_confs.append(round(conf, 4))
                if conf >= deer_tau:
                    stop_reason = f"{method}_early_stop"
                    used_boxed_prefix = True
                    accepted_trial_ids = list(trial_ids)
                    next_logits = t_logits
                    if closed_brace:
                        ans_ids = list(trial_ids)
                    break
                else:
                    rej_trial_tokens += len(inject_close_ids) + len(trial_ids)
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

    t_ans0 = time.perf_counter()
    if stop_reason in ("dualgate_early_stop", "otv_every_early_stop", "periodic_1024_early_stop", "budget_stop"):
        used_boxed_prefix = True
        past_kv, next_logits = feed_tokens_seq1(model, inject_close_ids, past_kv)

    if stop_reason != "eos_in_think":
        if stop_reason in ("deer_095_early_stop", "deer_099_early_stop") and ans_ids:
            pass
        else:
            if accepted_trial_ids:
                ans_ids = list(accepted_trial_ids)
            rem = (args.trial_max_tokens if used_boxed_prefix else args.max_answer_tokens) - len(ans_ids)
            for _ in range(max(0, rem)):
                a_tok = int(next_logits.argmax(dim=-1).item())
                if a_tok in eos_ids:
                    break
                ans_ids.append(a_tok)
                if used_boxed_prefix:
                    t_txt = tokenizer.decode(ans_ids, skip_special_tokens=False)
                    _, got_b = extract_boxed_prefix_and_end(t_txt)
                    if got_b or "\n" in t_txt:
                        break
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
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    raw_ans = tokenizer.decode(ans_ids, skip_special_tokens=True)
    if used_boxed_prefix:
        pred_ans, got_b = extract_boxed_prefix_and_end(raw_ans)
        fmt_fail = not got_b and (pred_ans is None)
    else:
        pred_ans = extract_math_answer(raw_ans)
        fmt_fail = ("\\boxed" not in raw_ans)

    del past_kv, out
    torch.cuda.empty_cache()

    main_think_ms = max(0.0, t_think_ms - ch1_ms - ch2_ms - gdn_snap_ms - trial_dec_ms - gdn_restore_ms)
    return {
        "method": method,
        "stop_reason": stop_reason,
        "pred_answer": pred_ans,
        "format_fail": bool(fmt_fail),
        "thinking_tokens": len(think_ids),
        "answer_tokens": len(ans_ids),
        "rejected_trial_tokens": rej_trial_tokens,
        "total_tokens": len(think_ids) + len(ans_ids) + rej_trial_tokens,
        "verify_calls": verify_calls,
        "deer_confs": deer_confs,
        "t_total_ms": round(t_total_ms, 2),
        "t_prefill_ms": round(t_prefill_ms, 2),
        "t_think_ms": round(t_think_ms, 2),
        "t_main_think_ms": round(main_think_ms, 2),
        "t_ans_ms": round(t_ans_ms, 2),
        "ch1_ms": round(ch1_ms, 2),
        "ch2_ms": round(ch2_ms, 2),
        "gdn_snap_ms": round(gdn_snap_ms, 2),
        "trial_dec_ms": round(trial_dec_ms, 2),
        "gdn_restore_ms": round(gdn_restore_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()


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
    st = torch.load(Path(args.ckpt_dir) / f"seed_{args.seed}_probe.pt", map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(st)

    g_models = fit_causal_g1_and_g2(
        Path(args.kt1_probe_dir), Path(args.kt1_feat_dir), list(probe.full_attn_layers), seed=args.seed
    )

    # Deterministic sampling frame (seed=42, zero exclusions; draw 20-pool first so n=15 is an exact prefix)
    rng = random.Random(args.seed)
    gsm_all = [r for r in load_jsonl(Path(args.gsm8k_jsonl)) if r.get("core_eval", True)]
    math_all = load_jsonl(Path(args.math500_jsonl))
    gsm_items = rng.sample(gsm_all, min(max(20, args.n_gsm8k), len(gsm_all)))[: args.n_gsm8k]
    by_lvl: dict[int, list[dict]] = {}
    for r in math_all:
        by_lvl.setdefault(int(r.get("level", 3)), []).append(r)
    math_items = []
    per_lvl = max(1, args.n_math500 // 5)
    for lv in sorted(by_lvl.keys()):
        pool = rng.sample(by_lvl[lv], min(max(4, per_lvl), len(by_lvl[lv])))
        math_items.extend(pool[:per_lvl])
    math_items = math_items[: args.n_math500]

    methods_all = ["full", "deer_095", "deer_099", "otv_every", "periodic_1024", "dualgate"]
    task_map = {"gsm8k": gsm_items, "math500": math_items}
    summary_by_task: dict[str, Any] = {}

    with LiveDriftTracker(probe.layers, probe.full_attn_layers) as tracker:
        _ = model(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long, device="cuda:0"), use_cache=True)
        torch.cuda.synchronize()

        for task_name in args.tasks:
            items = task_map[task_name]
            out_jsonl = run_dir / f"{task_name}_live_episodes.jsonl"
            existing: dict[tuple[str, str], dict] = {}
            if args.resume and out_jsonl.exists():
                for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        existing[(r["sample_id"], r["method"])] = r
                print(f"[Resume {task_name}] Loaded {len(existing)} completed episodes from {out_jsonl}", flush=True)
            per_m: dict[str, list[dict]] = {m: [] for m in methods_all}
            mode = "a" if (args.resume and out_jsonl.exists()) else "w"
            with out_jsonl.open(mode, encoding="utf-8") as fh:
                for idx, rec in enumerate(items):
                    prompt_text = build_math_prompt(tokenizer, rec)
                    order = list(methods_all)
                    rng.shuffle(order)
                    item_seed = args.seed * 10000 + idx
                    for m in order:
                        key = (rec["sample_id"], m)
                        if key in existing:
                            ep = existing[key]
                        else:
                            ep = run_math_episode(model, tokenizer, probe, tracker, g_models, prompt_text, m, args, item_seed)
                            ep["sample_id"] = rec["sample_id"]
                            ep["level"] = rec.get("level")
                            ep["correct"] = bool(answers_equivalent(ep["pred_answer"], rec.get("reference_answer")))
                            fh.write(json.dumps(ep) + "\n")
                            fh.flush()
                        per_m[m].append(ep)
                    print(
                        f"[v4 Math Live {task_name}] {idx+1}/{len(items)} | "
                        + " | ".join(
                            f"{m}:{int(per_m[m][-1]['correct'])}({per_m[m][-1]['t_total_ms']/1000:.1f}s,c={per_m[m][-1]['verify_calls']})"
                            for m in methods_all
                        ),
                        flush=True,
                    )

            full_ws = [x["t_total_ms"] / 1000.0 for x in per_m["full"]]
            full_cor = [float(x["correct"]) for x in per_m["full"]]
            full_tok = sum(x["total_tokens"] for x in per_m["full"])
            dg_ws = [x["t_total_ms"] / 1000.0 for x in per_m["dualgate"]]
            dg_cor = [float(x["correct"]) for x in per_m["dualgate"]]

            tsum: dict[str, Any] = {"sample_ids": [r["sample_id"] for r in items]}
            for m in methods_all:
                eps = per_m[m]
                ws = [x["t_total_ms"] / 1000.0 for x in eps]
                cors = [float(x["correct"]) for x in eps]
                t_s = max(sum(ws), 1e-6)
                tok = sum(x["total_tokens"] for x in eps)
                utok = sum(x["thinking_tokens"] + x["answer_tokens"] for x in eps)
                tsum[m] = {
                    "n": len(eps),
                    "acc_pct": round(float(np.mean(cors) * 100.0), 2),
                    "delta_acc_vs_full_pp": round(float((np.mean(cors) - np.mean(full_cor)) * 100.0), 2),
                    "delta_acc_vs_full_ci95": paired_diff_bootstrap(cors, full_cor, 100.0),
                    "format_fail_count": sum(int(x["format_fail"]) for x in eps),
                    "mean_total_tokens": round(tok / len(eps), 1),
                    "token_save_vs_full_pct": round((1.0 - tok / max(full_tok, 1.0)) * 100.0, 2),
                    "mean_rej_trial_tokens": round(float(np.mean([x["rejected_trial_tokens"] for x in eps])), 1),
                    "mean_verify_calls": round(float(np.mean([x["verify_calls"] for x in eps])), 2),
                    "total_wall_s": round(t_s, 2),
                    "mean_total_s": round(float(np.mean(ws)), 2),
                    "p50_total_s": round(float(np.percentile(ws, 50)), 2),
                    "speedup_vs_full": round(sum(full_ws) / t_s, 3),
                    "speedup_vs_full_ci95": paired_ratio_bootstrap(full_ws, ws),
                    "time_ratio_vs_dualgate": round(t_s / max(sum(dg_ws), 1e-6), 3),
                    "time_ratio_vs_dualgate_ci95": paired_ratio_bootstrap(ws, dg_ws),
                    "delta_acc_vs_dualgate_ci95": paired_diff_bootstrap(cors, dg_cor, 100.0),
                    "useful_tok_per_s": round(utok / t_s, 2),
                    "serial_completions_per_min": round(len(eps) * 60.0 / t_s, 2),
                    "mean_prefill_ms": round(float(np.mean([x["t_prefill_ms"] for x in eps])), 1),
                    "mean_main_think_ms": round(float(np.mean([x["t_main_think_ms"] for x in eps])), 1),
                    "mean_ans_ms": round(float(np.mean([x["t_ans_ms"] for x in eps])), 1),
                    "mean_trial_dec_ms": round(float(np.mean([x["trial_dec_ms"] for x in eps])), 1),
                    "mean_gdn_snap_restore_ms": round(float(np.mean([x["gdn_snap_ms"] + x["gdn_restore_ms"] for x in eps])), 2),
                    "mean_ch1_ms": round(float(np.mean([x["ch1_ms"] for x in eps])), 2),
                    "mean_ch2_ms": round(float(np.mean([x["ch2_ms"] for x in eps])), 2),
                    "max_peak_vram_mb": round(max(x["peak_vram_mb"] for x in eps), 1),
                }
            summary_by_task[task_name] = tsum
            print(f"\n=== V4 MATH LIVE SUMMARY ({task_name}) ===\n{json.dumps(tsum, indent=2)}", flush=True)

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "summary": summary_by_task,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL DONE -> {run_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
