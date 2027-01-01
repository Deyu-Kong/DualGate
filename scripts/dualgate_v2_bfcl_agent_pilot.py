#!/usr/bin/env python3
"""DualGate v2 Kill-Test 3: Long-Horizon Multi-Turn Agent Pilot (BFCL v4 Multi-Turn Base).

Evaluates Qwen3.5-9B on the official deterministic local BFCL v4 Multi-Turn Python environment
(GorillaFileSystem, MathAPI, MessageAPI, TicketAPI, TradingBot, TravelAPI, TwitterAPI,
VehicleControlAPI — zero Docker, zero user-simulator randomness, official state+response checker).

Compares in the EXACT same PyTorch/HF+SDPA engine across multi-turn agent trajectories:
  1. Full CoT (per-step thinking cap 2048/4096)
  2. DualGate (strict causal 256-grid, re-fitted math Gate 1 + frozen math Gate 2 seed 42)
  3. Budget Forcing (per-step thinking cap 512)

Measures:
  - Official BFCL multi-turn task completion rate (exact state + response match),
  - Cumulative thinking tokens & wall-clock latency across all turns and sub-steps,
  - Per-turn overthinking statistics and zero-shot Gate-2 probability behavior.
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

from state_inference.kv_probe.hybrid_active_probe import FrozenFullAttnKV, HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.parsing import default_thinking_tags

# Reuse shared online helpers from dualgate_v2_code_pilot
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dualgate_v2_code_pilot import (  # noqa: E402
    LiveDriftTracker,
    compute_online_ch1_features,
    extract_kv_from_cache,
    fit_causal_g1_and_g2,
    sample_next_token,
    sigmoid_scalar,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ckpt-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001")
    p.add_argument("--kt1-probe-dir", required=True)
    p.add_argument("--kt1-feat-dir", required=True)
    p.add_argument("--bfcl-dir", default="data/dualgate_v2/bfcl")
    p.add_argument("--bfcl-pkg-dir", default="data/dualgate_v2/bfcl_pkg")
    p.add_argument("--n-tasks", type=int, default=20)
    p.add_argument("--max-substeps-per-turn", type=int, default=8)
    p.add_argument("--max-thinking-tokens", type=int, default=2048)
    p.add_argument("--budget-cap", type=int, default=512)
    p.add_argument("--max-answer-tokens", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--w", type=int, default=2)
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


def load_bfcl_tools_for_entry(bfcl_dir: Path, entry: dict) -> tuple[list[dict], dict[str, dict]]:
    """Build OpenAI/Qwen3.5 `tools` list and parameter schema map for a BFCL multi-turn entry."""
    from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING

    excluded = set(entry.get("excluded_function") or [])
    tools: list[dict] = []
    schema_map: dict[str, dict] = {}
    for cls_name in entry["involved_classes"]:
        doc_file = bfcl_dir / "func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls_name]
        for fn_doc in load_jsonl(doc_file):
            name = fn_doc["name"]
            if name in excluded:
                continue
            params = dict(fn_doc.get("parameters") or {})
            if params.get("type") == "dict":
                params["type"] = "object"
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": fn_doc.get("description", ""),
                        "parameters": params,
                    },
                }
            )
            schema_map[name] = params.get("properties") or {}
    return tools, schema_map


def _coerce_param_value(raw_val: str, prop_schema: dict | None) -> Any:
    s = raw_val.strip()
    ptype = (prop_schema or {}).get("type", "").lower()
    if ptype == "boolean":
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(s)
        except ValueError:
            pass
    if ptype in ("float", "number"):
        try:
            return float(s)
        except ValueError:
            pass
    if ptype in ("array", "list", "dict", "object"):
        try:
            return json.loads(s)
        except Exception:
            pass
    # General literal fallback
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() in ("null", "none"):
        return None
    if ptype == "string":
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        return s
    try:
        return json.loads(s)
    except Exception:
        return s


def parse_qwen35_tool_calls(text: str, schema_map: dict[str, dict]) -> list[tuple[str, dict[str, Any], str]]:
    """Parse Qwen3.5 XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` blocks.

    Returns list of `(func_name, kwargs_dict, python_call_string)`.
    """
    calls: list[tuple[str, dict[str, Any], str]] = []
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
    for blk in blocks:
        # Format A: Qwen3.5 native XML
        m_fn = re.search(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", blk, flags=re.DOTALL)
        if m_fn:
            fn_name = m_fn.group(1).strip()
            body = m_fn.group(2)
            props = schema_map.get(fn_name, {})
            kwargs: dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", body, flags=re.DOTALL):
                k = pm.group(1).strip()
                v = _coerce_param_value(pm.group(2), props.get(k))
                kwargs[k] = v
            arg_str = ", ".join(f"{k}={repr(v)}" for k, v in kwargs.items())
            calls.append((fn_name, kwargs, f"{fn_name}({arg_str})"))
            continue
        # Format B: JSON fallback
        try:
            obj = json.loads(blk)
            fn_name = str(obj["name"])
            kwargs = dict(obj.get("arguments") or {})
            arg_str = ", ".join(f"{k}={repr(v)}" for k, v in kwargs.items())
            calls.append((fn_name, kwargs, f"{fn_name}({arg_str})"))
        except Exception:
            continue
    return calls


@torch.no_grad()
def generate_agent_step(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    tracker: LiveDriftTracker,
    g_models: dict[str, Any],
    prompt_text: str,
    method: str,  # "full" | "dualgate" | "budget_512"
    args: argparse.Namespace,
    step_seed: int,
) -> dict[str, Any]:
    full_attn_layers = list(probe.full_attn_layers)
    _, end_tag = default_thinking_tags("qwen3")
    end_think_ids = tokenizer.encode(end_tag, add_special_tokens=False)
    end_think_tok = end_think_ids[0] if len(end_think_ids) == 1 else None
    inject_close_ids = tokenizer.encode(f"\n{end_tag}\n", add_special_tokens=False)
    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    think_cap = args.budget_cap if method == "budget_512" else args.max_thinking_tokens
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    gen = torch.Generator(device="cuda:0").manual_seed(step_seed)
    seen_tokens: set[int] = set()

    tracker.reset()
    tracker.enabled = (method == "dualgate")
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0"), use_cache=True)
    past_kv = out.past_key_values
    next_logits = out.logits[0, -1, :]

    think_ids: list[int] = []
    ans_ids: list[int] = []
    stop_reason = "natural_end_think"
    ch1_ms = 0.0
    ch2_ms = 0.0
    verify_calls = 0
    n_hit = 0
    p_ch2_vals: list[float] = []

    for step in range(1, think_cap + 1):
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

        if method == "dualgate" and (step % args.stride == 0):
            tc1 = time.perf_counter()
            d_drift, s_drift = tracker.snapshot_and_roll()
            kv_ro = extract_kv_from_cache(past_kv, full_attn_layers)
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
                p_ch2_vals.append(round(p_ch2, 4))
                if math.isfinite(p_ch2) and p_ch2 >= args.tau2:
                    stop_reason = "dualgate_early_stop"
                    break
                else:
                    n_hit = 0
    else:
        stop_reason = "budget_stop"

    tracker.enabled = False
    if stop_reason in ("dualgate_early_stop", "budget_stop"):
        out = model(
            input_ids=torch.tensor([inject_close_ids], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :]

    if stop_reason != "eos_in_think":
        for _ in range(args.max_answer_tokens):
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
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ans_text = tokenizer.decode(ans_ids, skip_special_tokens=False)
    del past_kv, out
    torch.cuda.empty_cache()

    return {
        "stop_reason": stop_reason,
        "thinking_tokens": len(think_ids),
        "answer_tokens": len(ans_ids),
        "verify_calls": verify_calls,
        "ch1_ms": round(ch1_ms, 2),
        "ch2_ms": round(ch2_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "p_ch2_vals": p_ch2_vals,
        "answer_text": ans_text,
    }


def run_bfcl_task(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    tracker: LiveDriftTracker,
    g_models: dict[str, Any],
    entry: dict,
    gt: list[list[str]],
    bfcl_dir: Path,
    method: str,
    args: argparse.Namespace,
    task_seed: int,
) -> dict[str, Any]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

    tools, schema_map = load_bfcl_tools_for_entry(bfcl_dir, entry)
    messages: list[dict] = []
    model_turns_decoded: list[list[list[str]]] = []
    run_tag = f"live_{method}_{task_seed}"

    total_think = 0
    total_ans = 0
    total_wall_ms = 0.0
    total_calls = 0
    total_steps = 0
    early_stop_steps = 0
    all_p_ch2: list[float] = []

    for turn_idx, user_turn_msgs in enumerate(entry["question"]):
        messages.extend(user_turn_msgs)
        turn_decoded_steps: list[list[str]] = []

        for sub_idx in range(args.max_substeps_per_turn):
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            step_res = generate_agent_step(
                model,
                tokenizer,
                probe,
                tracker,
                g_models,
                prompt_text,
                method,
                args,
                step_seed=task_seed * 100 + turn_idx * 10 + sub_idx,
            )
            total_steps += 1
            total_think += step_res["thinking_tokens"]
            total_ans += step_res["answer_tokens"]
            total_wall_ms += step_res["wall_ms"]
            total_calls += step_res["verify_calls"]
            all_p_ch2.extend(step_res["p_ch2_vals"])
            if step_res["stop_reason"] == "dualgate_early_stop":
                early_stop_steps += 1

            parsed = parse_qwen35_tool_calls(step_res["answer_text"], schema_map)
            if not parsed:
                # Model responded in natural language -> end of this user turn
                messages.append({"role": "assistant", "content": step_res["answer_text"].strip()})
                break

            call_strs = [c[2] for c in parsed]
            turn_decoded_steps.append(call_strs)

            # Append assistant tool_call message and execute against official BFCL Python environment
            messages.append({"role": "assistant", "content": step_res["answer_text"].strip()})
            exec_results, _ = execute_multi_turn_func_call(
                func_call_list=call_strs,
                initial_config=entry["initial_config"],
                involved_classes=entry["involved_classes"],
                model_name=run_tag,
                test_entry_id=entry["id"],
                long_context=False,
                is_evaL_run=False,
            )
            for (fn_name, _kw, _cs), res_str in zip(parsed, exec_results):
                messages.append({"role": "tool", "name": fn_name, "content": str(res_str)})

        model_turns_decoded.append(turn_decoded_steps)

    # Official BFCL state + response verification
    eval_res = multi_turn_checker(
        model_turns_decoded,
        gt,
        entry,
        "multi_turn_base",
        f"eval_{method}_{task_seed}",
    )
    return {
        "id": entry["id"],
        "method": method,
        "n_turns": len(entry["question"]),
        "n_steps": total_steps,
        "early_stop_steps": early_stop_steps,
        "passed": bool(eval_res.get("valid", False)),
        "error_type": eval_res.get("error_type"),
        "total_thinking_tokens": total_think,
        "total_answer_tokens": total_ans,
        "total_tokens": total_think + total_ans,
        "mean_think_per_step": round(total_think / max(total_steps, 1), 1),
        "verify_calls": total_calls,
        "total_wall_s": round(total_wall_ms / 1000.0, 2),
        "p_ch2_samples": all_p_ch2,
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(args.bfcl_pkg_dir).resolve()))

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
    st = torch.load(Path(args.ckpt_dir) / f"seed_{args.seed}_probe.pt", map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(st)

    g_models = fit_causal_g1_and_g2(
        Path(args.kt1_probe_dir), Path(args.kt1_feat_dir), list(probe.full_attn_layers), seed=args.seed
    )

    bfcl_dir = Path(args.bfcl_dir)
    entries = load_jsonl(bfcl_dir / "BFCL_v4_multi_turn_base.json")
    gts = {r["id"]: r["ground_truth"] for r in load_jsonl(bfcl_dir / "possible_answer_multi_turn_base.json")}

    rng = random.Random(args.seed)
    pilot_entries = rng.sample(entries, min(args.n_tasks, len(entries)))

    per_method: dict[str, list[dict]] = {"full": [], "dualgate": [], "budget_512": []}
    out_jsonl = run_dir / "bfcl_pilot_episodes.jsonl"

    with LiveDriftTracker(probe.layers, probe.full_attn_layers) as tracker:
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for idx, entry in enumerate(pilot_entries):
                methods = ["full", "dualgate", "budget_512"]
                rng.shuffle(methods)
                for m in methods:
                    res = run_bfcl_task(
                        model,
                        tokenizer,
                        probe,
                        tracker,
                        g_models,
                        entry,
                        gts[entry["id"]],
                        bfcl_dir,
                        m,
                        args,
                        task_seed=args.seed * 1000 + idx,
                    )
                    per_method[m].append(res)
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                print(
                    f"[BFCL Agent Pilot] {idx+1}/{len(pilot_entries)} ({entry['id']}) | "
                    + " | ".join(
                        f"{m}: pass={per_method[m][-1]['passed']} think={per_method[m][-1]['total_thinking_tokens']} {per_method[m][-1]['total_wall_s']}s"
                        for m in ("full", "dualgate", "budget_512")
                    ),
                    flush=True,
                )

    summary: dict[str, Any] = {}
    full_t = sum(x["total_wall_s"] for x in per_method["full"])
    full_tok = sum(x["total_tokens"] for x in per_method["full"])
    for m, eps in per_method.items():
        t_sum_s = max(sum(x["total_wall_s"] for x in eps), 1e-6)
        tok_sum = sum(x["total_tokens"] for x in eps)
        step_sum = sum(x["n_steps"] for x in eps)
        wall_list = [x["total_wall_s"] for x in eps]
        summary[m] = {
            "n": len(eps),
            "task_pass_rate_pct": round(float(np.mean([x["passed"] for x in eps]) * 100.0), 2),
            "mean_steps": round(float(np.mean([x["n_steps"] for x in eps])), 2),
            "mean_thinking_tokens": round(float(np.mean([x["total_thinking_tokens"] for x in eps])), 1),
            "mean_total_tokens": round(float(np.mean([x["total_tokens"] for x in eps])), 1),
            "token_save_vs_full_pct": round((1.0 - tok_sum / max(full_tok, 1.0)) * 100.0, 2),
            "total_wall_s": round(t_sum_s, 2),
            "mean_wall_s": round(float(np.mean(wall_list)), 2),
            "p50_wall_s": round(float(np.percentile(wall_list, 50)), 2),
            "p95_wall_s": round(float(np.percentile(wall_list, 95)), 2),
            "speedup_vs_full": round(full_t / t_sum_s, 3),
            "throughput_tok_per_s": round(tok_sum / t_sum_s, 2),
            "steps_per_min": round(step_sum * 60.0 / t_sum_s, 2),
            "tasks_per_hour": round(len(eps) * 3600.0 / t_sum_s, 2),
            "mean_verify_calls": round(float(np.mean([x["verify_calls"] for x in eps])), 2),
        }

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "summary": summary,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== BFCL AGENT PILOT SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
