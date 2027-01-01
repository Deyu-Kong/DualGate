#!/usr/bin/env python3
"""DualGate v4 Paired MBPP-15 Code-Fence A/B & Single-Token GDN Injection Verification (P0-5).

Tests the EXACT same 15 MBPP problems from v2-code-adapt-live-timing-001 under 4
interleaved methods inside the identical PyTorch/HF+SDPA engine, fixing the
Qwen3.5 GDN multi-token state-reset bug (`seq_len == 1` suffix injection):
  1. full             : Full CoT (2048 think cap + single-tok forced closure)
  2. deer_095         : DEER serial (tau=0.95, 50-tok code trial, single-tok prefix + real 24L GDN snapshot/restore)
  3. dualgate_nofence : DualGate (code-adapted seed-42 probe, single-tok `\\n</think>\\n` injection)
  4. dualgate_fence   : DualGate (code-adapted seed-42 probe, single-tok `\\n</think>\\n```python\\n` injection)

Reports per-problem pass/fail flips, failure categories (format vs NameError/TypeError/AssertionError/timeout),
and paired bootstrap 95% CIs on latency ratio and pass@1 delta.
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
from state_inference.thinking.parsing import default_thinking_tags

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dualgate_v2_code_pilot import (  # noqa: E402
    LiveDriftTracker,
    build_code_prompt,
    compute_online_ch1_features,
    extract_kv_from_cache,
    fit_causal_g1_and_g2,
    grade_mbpp,
    restore_hybrid_cache,
    sample_next_token,
    sigmoid_scalar,
    snapshot_hybrid_cache,
)
from dualgate_v4_math_live_timing import (  # noqa: E402
    feed_tokens_seq1,
    paired_diff_bootstrap,
    paired_ratio_bootstrap,
)


EXACT_15_IDS = [
    "mbpp:test:496", "mbpp:test:157", "mbpp:test:242", "mbpp:test:30", "mbpp:test:137",
    "mbpp:test:475", "mbpp:test:224", "mbpp:test:141", "mbpp:test:95", "mbpp:test:89",
    "mbpp:test:31", "mbpp:test:464", "mbpp:test:503", "mbpp:test:64", "mbpp:test:203",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", default="v4-mbpp15-fence-ab")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--probe-ckpt", default="results/runs/dualgate-v2/v2-code-adapt-001/code_adapted_seed42_probe.pt")
    p.add_argument("--kt1-probe-dir", default="results/runs/dualgate-v2/v2-multidomain-vllm-001")
    p.add_argument("--kt1-feat-dir", default="results/runs/dualgate-v2/v2-code-adapt-001")
    p.add_argument("--mbpp-jsonl", default="data/dualgate_v2/mbpp_test_200.jsonl")
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--w", type=int, default=2)
    p.add_argument("--deer-tau", type=float, default=0.95)
    p.add_argument("--mbpp-trial-tokens", type=int, default=50)
    p.add_argument("--max-thinking-tokens", type=int, default=2048)
    p.add_argument("--max-answer-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def classify_failure(passed: bool, msg: str, raw_ans: str) -> str:
    if passed:
        return "pass"
    if "SyntaxError" in msg or "IndentationError" in msg or "```" not in raw_ans:
        return "format_or_syntax"
    if "NameError" in msg:
        return "name_error"
    if "TypeError" in msg:
        return "type_error"
    if "AssertionError" in msg or "assertion_fail" in msg:
        return "assertion_fail"
    if "timeout" in msg:
        return "timeout"
    return "other_runtime"


@torch.no_grad()
def run_mbpp_episode(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    tracker: LiveDriftTracker,
    g_models: dict[str, Any],
    prompt_text: str,
    method: str,  # "full" | "deer_095" | "dualgate_nofence" | "dualgate_fence"
    args: argparse.Namespace,
    item_seed: int,
) -> dict[str, Any]:
    full_attn_layers = list(probe.full_attn_layers)
    full_attn_set = set(full_attn_layers)
    _, end_tag = default_thinking_tags("qwen3")
    end_think_ids = tokenizer.encode(end_tag, add_special_tokens=False)
    end_think_tok = end_think_ids[0] if len(end_think_ids) == 1 else None
    inject_nofence_ids = tokenizer.encode(f"\n{end_tag}\n", add_special_tokens=False)
    inject_fence_ids = tokenizer.encode(f"\n{end_tag}\n```python\n", add_special_tokens=False)
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    refl_regex = re.compile("|".join(NATIVE_REFLECTION_PATTERNS), flags=re.IGNORECASE)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    gen = torch.Generator(device="cuda:0").manual_seed(item_seed)
    seen_tokens: set[int] = set()

    is_dg = method in ("dualgate_nofence", "dualgate_fence")
    tracker.reset()
    tracker.enabled = is_dg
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
    accepted_prefix = ""
    accepted_trial_ids: list[int] = []
    deer_confs: list[float] = []

    n_hit = 0
    last_refl_pos = -10**9
    prev_scan_text = ""
    prev_scan_pos = 0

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

        if is_dg and (step % args.stride == 0):
            tc1 = time.perf_counter()
            kv_ro = extract_kv_from_cache(past_kv, full_attn_layers)
            d_drift, s_drift = tracker.snapshot_and_roll()
            feats = compute_online_ch1_features(kv_ro, d_drift, s_drift, full_attn_layers)
            x_vec = np.nan_to_num(np.array([[feats.get(c, 0.0) for c in g_models["cols"]]], dtype=np.float64))
            pr = float(np.clip(g_models["clf"].predict_proba(g_models["scaler"].transform(x_vec))[0, 1], 1e-6, 1.0 - 1e-6))
            sl1, ic1 = g_models["g1_platt"]
            p_ch1 = sigmoid_scalar(sl1 * math.log(pr / (1.0 - pr)) + ic1)
            ch1_ms += (time.perf_counter() - tc1) * 1000.0
            n_hit = (n_hit + 1) if (p_ch1 >= args.tau1) else 0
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
                if math.isfinite(p_ch2) and p_ch2 >= args.tau2:
                    stop_reason = "dualgate_early_stop"
                    break
                else:
                    n_hit = 0

        if method == "deer_095" and (step % 32 == 0):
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
                past_kv, t_logits = feed_tokens_seq1(model, inject_fence_ids, past_kv)
                trial_lps: list[float] = []
                trial_ids: list[int] = []
                for _ in range(args.mbpp_trial_tokens):
                    lp_all = F.log_softmax(t_logits.float(), dim=-1)
                    t_tok = int(lp_all.argmax(dim=-1).item())
                    t_lp = float(lp_all[t_tok].item())
                    if t_tok in eos_ids:
                        break
                    trial_ids.append(t_tok)
                    trial_lps.append(t_lp)
                    if "```" in tokenizer.decode(trial_ids[-6:], skip_special_tokens=False):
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
                if conf >= args.deer_tau:
                    stop_reason = "deer_early_stop"
                    accepted_prefix = "```python\n"
                    accepted_trial_ids = list(trial_ids)
                    next_logits = t_logits
                    break
                else:
                    rej_trial_tokens += len(inject_fence_ids) + len(trial_ids)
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
    if stop_reason in ("dualgate_early_stop", "budget_stop"):
        use_fence = (method == "dualgate_fence")
        inj = inject_fence_ids if use_fence else inject_nofence_ids
        if use_fence:
            accepted_prefix = "```python\n"
        past_kv, next_logits = feed_tokens_seq1(model, inj, past_kv)

    if stop_reason != "eos_in_think":
        if accepted_trial_ids:
            ans_ids = list(accepted_trial_ids)
        rem = args.max_answer_tokens - len(ans_ids)
        for _ in range(max(0, rem)):
            a_tok = int(next_logits.argmax(dim=-1).item())
            if a_tok in eos_ids:
                break
            ans_ids.append(a_tok)
            if accepted_prefix and "```" in tokenizer.decode(ans_ids[-6:], skip_special_tokens=False):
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

    raw_ans = accepted_prefix + tokenizer.decode(ans_ids, skip_special_tokens=True)
    del past_kv, out
    torch.cuda.empty_cache()

    main_think_ms = max(0.0, t_think_ms - ch1_ms - ch2_ms - gdn_snap_ms - trial_dec_ms - gdn_restore_ms)
    return {
        "method": method,
        "stop_reason": stop_reason,
        "raw_answer": raw_ans,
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
    st = torch.load(Path(args.probe_ckpt), map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(st)

    g_models = fit_causal_g1_and_g2(
        Path(args.kt1_probe_dir),
        Path(args.kt1_feat_dir),
        list(probe.full_attn_layers),
        seed=args.seed,
        train_split="mbpp_dev_train",
        cal_split="mbpp_dev_cal",
        logit_col="logit_code_adapt",
    )

    mbpp_all = {r["sample_id"]: r for r in load_jsonl(Path(args.mbpp_jsonl))}
    items = [mbpp_all[sid] for sid in EXACT_15_IDS]
    methods = ["full", "deer_095", "dualgate_nofence", "dualgate_fence"]
    rng = random.Random(args.seed)

    per_m: dict[str, list[dict]] = {m: [] for m in methods}
    out_jsonl = run_dir / "mbpp15_fence_ab_episodes.jsonl"

    with LiveDriftTracker(probe.layers, probe.full_attn_layers) as tracker:
        _ = model(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long, device="cuda:0"), use_cache=True)
        torch.cuda.synchronize()
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for idx, rec in enumerate(items):
                prompt_text = build_code_prompt(tokenizer, rec, "mbpp")
                order = list(methods)
                rng.shuffle(order)
                item_seed = args.seed * 10000 + idx
                for m in order:
                    ep = run_mbpp_episode(model, tokenizer, probe, tracker, g_models, prompt_text, m, args, item_seed)
                    passed, msg = grade_mbpp(ep["raw_answer"], rec)
                    ep["sample_id"] = rec["sample_id"]
                    ep["passed"] = bool(passed)
                    ep["grade_msg"] = msg
                    ep["failure_type"] = classify_failure(passed, msg, ep["raw_answer"])
                    per_m[m].append(ep)
                    fh.write(json.dumps(ep) + "\n")
                    fh.flush()
                print(
                    f"[v4 MBPP-15 A/B] {idx+1}/{len(items)} {rec['sample_id']} | "
                    + " | ".join(
                        f"{m}:{int(per_m[m][-1]['passed'])}({per_m[m][-1]['failure_type']},{per_m[m][-1]['t_total_ms']/1000:.1f}s)"
                        for m in methods
                    ),
                    flush=True,
                )

    full_ws = [x["t_total_ms"] / 1000.0 for x in per_m["full"]]
    full_pass = [float(x["passed"]) for x in per_m["full"]]
    full_tok = sum(x["total_tokens"] for x in per_m["full"])

    summary: dict[str, Any] = {"methods": {}, "per_problem_flips": []}
    for m in methods:
        eps = per_m[m]
        ws = [x["t_total_ms"] / 1000.0 for x in eps]
        ps = [float(x["passed"]) for x in eps]
        t_s = max(sum(ws), 1e-6)
        tok = sum(x["total_tokens"] for x in eps)
        ftypes: dict[str, int] = {}
        for x in eps:
            ftypes[x["failure_type"]] = ftypes.get(x["failure_type"], 0) + 1
        summary["methods"][m] = {
            "n": len(eps),
            "passed_count": int(sum(ps)),
            "pass_at_1_pct": round(float(np.mean(ps) * 100.0), 2),
            "delta_pass_vs_full_pp": round(float((np.mean(ps) - np.mean(full_pass)) * 100.0), 2),
            "delta_pass_vs_full_ci95": paired_diff_bootstrap(ps, full_pass, 100.0),
            "mean_total_tokens": round(tok / len(eps), 1),
            "token_save_vs_full_pct": round((1.0 - tok / max(full_tok, 1.0)) * 100.0, 2),
            "mean_verify_calls": round(float(np.mean([x["verify_calls"] for x in eps])), 2),
            "mean_total_s": round(float(np.mean(ws)), 2),
            "p50_total_s": round(float(np.percentile(ws, 50)), 2),
            "speedup_vs_full": round(sum(full_ws) / t_s, 3),
            "speedup_vs_full_ci95": paired_ratio_bootstrap(full_ws, ws),
            "mean_trial_dec_ms": round(float(np.mean([x["trial_dec_ms"] for x in eps])), 1),
            "mean_gdn_snap_restore_ms": round(float(np.mean([x["gdn_snap_ms"] + x["gdn_restore_ms"] for x in eps])), 2),
            "mean_ch1_ch2_ms": round(float(np.mean([x["ch1_ms"] + x["ch2_ms"] for x in eps])), 2),
            "failure_types": ftypes,
        }

    # Per-problem table
    for i, sid in enumerate(EXACT_15_IDS):
        summary["per_problem_flips"].append(
            {
                "sample_id": sid,
                **{
                    m: {
                        "passed": per_m[m][i]["passed"],
                        "stop_reason": per_m[m][i]["stop_reason"],
                        "failure_type": per_m[m][i]["failure_type"],
                        "grade_msg": per_m[m][i]["grade_msg"],
                        "think_tok": per_m[m][i]["thinking_tokens"],
                        "ans_tok": per_m[m][i]["answer_tokens"],
                        "total_s": round(per_m[m][i]["t_total_ms"] / 1000.0, 1),
                    }
                    for m in methods
                },
            }
        )

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "summary": summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== V4 MBPP-15 FENCE A/B DONE ===\n{json.dumps(summary['methods'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()
