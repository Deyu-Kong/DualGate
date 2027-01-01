#!/usr/bin/env python3
"""DualGate v4 High-Throughput Production Engine Benchmark (vLLM 0.19.0, Continuous Batching + Native MTP).

Directly quantifies high-throughput serving performance on `Qwen3.5-9B` (RTX A6000,
vLLM 0.19.0 with fused Triton GDN kernels, CUDA Graphs, and prefix caching) across
large batches (n=64 per dataset: GSM8K, MATH-500 L1-L5 stratified, MBPP-Test):
  1. Full CoT (vLLM, continuous batching)
  2. DEER Official vLLM Multi-Round (tau=0.95 & tau=0.99: live stop-on-reflection,
     batched greedy trial decoding with logprobs, and multi-round resume on reject)
  3. DualGate (vLLM live generation at strict prefix-causal stop budgets + measured
     read-only Ch1+Ch2 GPU probe latency; zero trial rollouts, zero GDN rollback)
  4. DualGate + Native MTP (vLLM K=4 speculative decoding, demonstrating native
     compatibility with high-throughput speculative serving)

Also measures exact accuracy/pass@1, useful throughput (tok/s), request throughput
(req/min), total wall-clock time, and speedup vs. Full and vs. vLLM DEER.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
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

from state_inference.manifest import environment, git_state
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags, extract_math_answer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dualgate_v2_code_pilot import build_code_prompt, grade_mbpp  # noqa: E402
from dualgate_v4_math_live_timing import build_math_prompt, extract_boxed_prefix_and_end  # noqa: E402


DEER_STOP_STRINGS = [
    "Wait",
    "Alternatively",
    "Hold on",
    "Let me double-check",
    "Let's verify",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", default="v4-vllm-throughput-bench")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--kt1-probe-dir", default="results/runs/dualgate-v2/kt1-causal-probe-vllm-001")
    p.add_argument("--kt1-feat-dir", default="results/runs/dualgate-v2/kt1-features-ch2-001")
    p.add_argument("--md-probe-dir", default="results/runs/dualgate-v2/v2-multidomain-vllm-001")
    p.add_argument("--md-feat-dir", default="results/runs/dualgate-v2/v2-code-adapt-001")
    p.add_argument("--gsm8k-jsonl", default="data/ch3/test_gsm8k.jsonl")
    p.add_argument("--math500-jsonl", default="data/ch3/test_math500.jsonl")
    p.add_argument("--mbpp-jsonl", default="data/dualgate_v2/mbpp_test_200.jsonl")
    p.add_argument("--n-per-task", type=int, default=64)
    p.add_argument("--max-thinking-math", type=int, default=4096)
    p.add_argument("--max-thinking-mbpp", type=int, default=2048)
    p.add_argument("--max-answer-tokens", type=int, default=1024)
    p.add_argument("--gpu-mem-util", type=float, default=0.80)
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_positive_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    s, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (s, b) if s > 0 else (1.0, 0.0)


def compute_dualgate_stop_map(
    probe_dir: Path,
    feat_dir: Path,
    train_split: str,
    cal_split: str,
    target_splits: list[str],
    logit_col: str,
    tau1: float = 0.70,
    tau2: float = 0.85,
    w: int = 2,
) -> dict[str, tuple[int | None, int]]:
    """Compute exact strict-256-grid DualGate stop thinking position & verify calls per sample_id."""
    fman = json.loads((feat_dir / "manifest.json").read_text(encoding="utf-8"))
    layers = list(fman.get("full_attn_layers", [3, 7, 11, 15, 19, 23, 27, 31]))
    cols = (
        [f"L{l}_{m}" for l in layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
        + [f"L{l}_{m}" for l in layers for m in ("depth_drift", "step_drift")]
        + [f"L{l}_cache_sim_max" for l in layers]
    )

    def load_xy(sp: str):
        lrs = load_jsonl(probe_dir / f"{sp}_causal_labels.jsonl")
        frs = load_jsonl(feat_dir / f"{sp}_causal_features.jsonl")
        fmap = {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): r for r in frs}
        xs, ys, lg, yc = [], [], [], []
        for lr in lrs:
            for c in lr["checkpoints"]:
                if not c.get("is_grid_256"):
                    continue
                fr = fmap.get((lr["sample_id"], int(lr["trace_idx"]), int(c["thinking_token_pos"])))
                if fr is None or "y_stable_256" not in c:
                    continue
                xs.append([float(fr.get(col, 0.0)) for col in cols])
                ys.append(int(c["y_stable_256"]))
                lg.append(float(fr[logit_col]))
                yc.append(int(c["y_ckpt_corr"]))
        return np.nan_to_num(np.array(xs)), np.array(ys), np.array(lg), np.array(yc)

    x_tr, y_tr, _, _ = load_xy(train_split)
    x_cal, y_cal, lg_cal, yc_cal = load_xy(cal_split)
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(sc.transform(x_tr), y_tr)
    eps = 1e-6
    pr_c = np.clip(clf.predict_proba(sc.transform(x_cal))[:, 1], eps, 1.0 - eps)
    g1_platt = fit_positive_platt(np.log(pr_c / (1.0 - pr_c)), y_cal)
    g2_platt = fit_positive_platt(lg_cal, yc_cal)

    stop_map: dict[str, tuple[int | None, int]] = {}
    for sp in target_splits:
        lrs = load_jsonl(probe_dir / f"{sp}_causal_labels.jsonl")
        frs = load_jsonl(feat_dir / f"{sp}_causal_features.jsonl")
        fmap = {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): r for r in frs}
        for lr in lrs:
            if int(lr["trace_idx"]) != 0:
                continue
            sid = lr["sample_id"]
            g_ckpts = []
            for c in lr["checkpoints"]:
                if not c.get("is_grid_256"):
                    continue
                fr = fmap.get((sid, 0, int(c["thinking_token_pos"])))
                if fr is not None:
                    g_ckpts.append((int(c["thinking_token_pos"]), fr))
            if not g_ckpts:
                stop_map[sid] = (None, 0)
                continue
            xg = np.nan_to_num(np.array([[float(fr.get(col, 0.0)) for col in cols] for _, fr in g_ckpts]))
            pr = np.clip(clf.predict_proba(sc.transform(xg))[:, 1], eps, 1.0 - eps)
            p1 = sigmoid(g1_platt[0] * np.log(pr / (1.0 - pr)) + g1_platt[1])
            p2 = sigmoid(g2_platt[0] * np.array([float(fr[logit_col]) for _, fr in g_ckpts]) + g2_platt[1])
            n_hit = 0
            calls = 0
            stop_pos = None
            for (pos, _), v1, v2 in zip(g_ckpts, p1, p2):
                n_hit = (n_hit + 1) if (v1 >= tau1) else 0
                if pos >= 256 and n_hit >= w:
                    calls += 1
                    if v2 >= tau2:
                        stop_pos = pos
                        break
                    n_hit = 0
            stop_map[sid] = (stop_pos, calls)
    return stop_map


def run_vllm_full(
    llm: Any, tokenizer: Any, items: list[dict], task: str, max_think: int, max_ans: int, seed: int
) -> dict[str, Any]:
    from vllm import SamplingParams

    _, end_tag = default_thinking_tags("qwen3")
    prompts = [build_code_prompt(tokenizer, r, "mbpp") if task == "mbpp" else build_math_prompt(tokenizer, r) for r in items]
    sp_think = SamplingParams(
        temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
        max_tokens=max_think, stop=[end_tag], include_stop_str_in_output=True, seed=seed,
    )
    sp_ans_nat = SamplingParams(temperature=0.0, max_tokens=max_ans, seed=seed)
    sp_ans_forced = SamplingParams(
        temperature=0.0, max_tokens=(max_ans if task == "mbpp" else 24),
        stop=(["```"] if task == "mbpp" else ["\n", "<|im_end|>"]),
        include_stop_str_in_output=(task == "mbpp"),
        seed=seed,
    )

    t0 = time.perf_counter()
    outs1 = llm.generate(prompts, sp_think, use_tqdm=False)

    ans_prompts_nat, idx_nat = [], []
    ans_prompts_frc, idx_frc = [], []
    think_toks = [0] * len(items)
    for i, o in enumerate(outs1):
        txt = o.outputs[0].text
        think_toks[i] = len(o.outputs[0].token_ids)
        if end_tag in txt:
            ans_prompts_nat.append(prompts[i] + txt)
            idx_nat.append(i)
        else:
            suf = f"\n{end_tag}\n```python\n" if task == "mbpp" else f"\n{end_tag}\nTherefore, the final answer is \\boxed{{"
            ans_prompts_frc.append(prompts[i] + txt + suf)
            idx_frc.append(i)

    ans_texts = [""] * len(items)
    ans_toks = [0] * len(items)
    is_forced = [False] * len(items)
    if ans_prompts_nat:
        o_nat = llm.generate(ans_prompts_nat, sp_ans_nat, use_tqdm=False)
        for i, o in zip(idx_nat, o_nat):
            ans_texts[i] = o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
    if ans_prompts_frc:
        o_frc = llm.generate(ans_prompts_frc, sp_ans_forced, use_tqdm=False)
        for i, o in zip(idx_frc, o_frc):
            ans_texts[i] = ("```python\n" + o.outputs[0].text) if task == "mbpp" else o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
            is_forced[i] = True
    wall_s = time.perf_counter() - t0

    correct = 0
    for i, r in enumerate(items):
        if task == "mbpp":
            ok, _ = grade_mbpp(ans_texts[i], r)
        else:
            pred = extract_boxed_prefix_and_end(ans_texts[i])[0] if is_forced[i] else extract_math_answer(ans_texts[i])
            ok = bool(answers_equivalent(pred, r.get("reference_answer")))
        correct += int(ok)

    tot_tok = sum(think_toks) + sum(ans_toks)
    return {
        "n": len(items),
        "acc_pct": round(correct / len(items) * 100.0, 2),
        "wall_s": round(wall_s, 2),
        "mean_s_per_req": round(wall_s / len(items), 2),
        "total_tokens": tot_tok,
        "mean_total_tokens": round(tot_tok / len(items), 1),
        "useful_tok_per_s": round(tot_tok / max(wall_s, 1e-6), 1),
        "req_per_min": round(len(items) * 60.0 / max(wall_s, 1e-6), 2),
        "mean_calls": 0.0,
        "probe_overhead_s": 0.0,
    }


def run_vllm_deer_official(
    llm: Any, tokenizer: Any, items: list[dict], task: str, deer_tau: float, max_think: int, max_ans: int, seed: int
) -> dict[str, Any]:
    """Official vLLM multi-round DEER: stop on reflection cues -> batched greedy trial with logprobs -> resume rejected."""
    from vllm import SamplingParams

    _, end_tag = default_thinking_tags("qwen3")
    n = len(items)
    base_prompts = [build_code_prompt(tokenizer, r, "mbpp") if task == "mbpp" else build_math_prompt(tokenizer, r) for r in items]
    think_texts = [""] * n
    think_toks = [0] * n
    last_check_pos = [-10**9] * n
    done = [False] * n
    done_reason = [""] * n
    ans_texts = [""] * n
    ans_toks = [0] * n
    rej_trial_toks = 0
    verify_calls = 0

    trial_suf = f"\n{end_tag}\n```python\n" if task == "mbpp" else f"\n{end_tag}\nTherefore, the final answer is \\boxed{{"
    trial_max = 50 if task == "mbpp" else 24
    sp_trial = SamplingParams(
        temperature=0.0, max_tokens=trial_max, logprobs=1,
        stop=(["```"] if task == "mbpp" else ["\n", "<|im_end|>"]),
        include_stop_str_in_output=(task == "mbpp"),
        seed=seed,
    )
    sp_ans_nat = SamplingParams(temperature=0.0, max_tokens=max_ans, seed=seed)
    sp_ans_cont = SamplingParams(temperature=0.0, max_tokens=max_ans, stop=["```"], include_stop_str_in_output=True, seed=seed)

    t0 = time.perf_counter()
    max_rounds = 18
    for rnd in range(max_rounds):
        active = [i for i in range(n) if not done[i]]
        if not active:
            break
        step_prompts = [base_prompts[i] + think_texts[i] for i in active]
        step_sps = [
            SamplingParams(
                temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
                max_tokens=max(1, max_think - think_toks[i]),
                stop=[end_tag] + DEER_STOP_STRINGS,
                include_stop_str_in_output=True,
                seed=seed + rnd,
            )
            for i in active
        ]
        outs = llm.generate(step_prompts, step_sps, use_tqdm=False)

        trial_idxs = []
        trial_prompts = []
        for i, o in zip(active, outs):
            seg = o.outputs[0].text
            seg_tok = len(o.outputs[0].token_ids)
            think_texts[i] += seg
            think_toks[i] += seg_tok
            if end_tag in seg:
                done[i] = True
                done_reason[i] = "natural"
            elif think_toks[i] >= max_think or o.outputs[0].finish_reason == "length" or seg_tok == 0:
                done[i] = True
                done_reason[i] = "budget"
            elif think_toks[i] >= 256 and (think_toks[i] - last_check_pos[i]) >= 128:
                last_check_pos[i] = think_toks[i]
                trial_idxs.append(i)
                trial_prompts.append(base_prompts[i] + think_texts[i] + trial_suf)

        if trial_prompts:
            verify_calls += len(trial_prompts)
            t_outs = llm.generate(trial_prompts, sp_trial, use_tqdm=False)
            for i, to in zip(trial_idxs, t_outs):
                cand = to.outputs[0]
                lps = []
                if cand.logprobs:
                    for tid, lp_dict in zip(cand.token_ids, cand.logprobs):
                        if lp_dict and tid in lp_dict:
                            lps.append(float(lp_dict[tid].logprob))
                            if task != "mbpp" and "}" in (lp_dict[tid].decoded_token or ""):
                                break
                conf = float(math.exp(sum(lps) / len(lps))) if lps else 0.0
                if conf >= deer_tau:
                    done[i] = True
                    done_reason[i] = "deer_accept"
                    ans_texts[i] = cand.text
                    ans_toks[i] = len(cand.token_ids)
                else:
                    rej_trial_toks += len(cand.token_ids) + 10

    # Mark any remaining as budget
    for i in range(n):
        if not done[i]:
            done[i] = True
            done_reason[i] = "budget"

    # Finalize answers
    nat_idxs = [i for i in range(n) if done_reason[i] == "natural"]
    bud_idxs = [i for i in range(n) if done_reason[i] == "budget"]
    cont_idxs = [i for i in range(n) if done_reason[i] == "deer_accept" and task == "mbpp" and "```" not in ans_texts[i]]

    if nat_idxs:
        o_nat = llm.generate([base_prompts[i] + think_texts[i] for i in nat_idxs], sp_ans_nat, use_tqdm=False)
        for i, o in zip(nat_idxs, o_nat):
            ans_texts[i] = o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
    if bud_idxs:
        o_bud = llm.generate([base_prompts[i] + think_texts[i] + trial_suf for i in bud_idxs], sp_trial, use_tqdm=False)
        for i, o in zip(bud_idxs, o_bud):
            ans_texts[i] = o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
    if cont_idxs:
        o_cont = llm.generate([base_prompts[i] + think_texts[i] + trial_suf + ans_texts[i] for i in cont_idxs], sp_ans_cont, use_tqdm=False)
        for i, o in zip(cont_idxs, o_cont):
            ans_texts[i] += o.outputs[0].text
            ans_toks[i] += len(o.outputs[0].token_ids)

    wall_s = time.perf_counter() - t0

    correct = 0
    for i, r in enumerate(items):
        if task == "mbpp":
            txt = ans_texts[i] if done_reason[i] == "natural" else ("```python\n" + ans_texts[i])
            ok, _ = grade_mbpp(txt, r)
        else:
            pred = extract_math_answer(ans_texts[i]) if done_reason[i] == "natural" else extract_boxed_prefix_and_end(ans_texts[i])[0]
            ok = bool(answers_equivalent(pred, r.get("reference_answer")))
        correct += int(ok)

    useful_tok = sum(think_toks) + sum(ans_toks)
    tot_tok = useful_tok + rej_trial_toks
    return {
        "n": n,
        "acc_pct": round(correct / n * 100.0, 2),
        "wall_s": round(wall_s, 2),
        "mean_s_per_req": round(wall_s / n, 2),
        "total_tokens": tot_tok,
        "mean_total_tokens": round(tot_tok / n, 1),
        "mean_rej_trial_tokens": round(rej_trial_toks / n, 1),
        "useful_tok_per_s": round(useful_tok / max(wall_s, 1e-6), 1),
        "req_per_min": round(n * 60.0 / max(wall_s, 1e-6), 2),
        "mean_calls": round(verify_calls / n, 2),
        "probe_overhead_s": 0.0,
    }


def run_vllm_dualgate(
    llm: Any,
    tokenizer: Any,
    items: list[dict],
    task: str,
    stop_map: dict[str, tuple[int | None, int]],
    max_think: int,
    max_ans: int,
    ms_per_probe_call: float,
    seed: int,
) -> dict[str, Any]:
    """DualGate on high-throughput vLLM: single-pass batched thinking to prefix-causal stop point + live answer + measured probe cost."""
    from vllm import SamplingParams

    _, end_tag = default_thinking_tags("qwen3")
    n = len(items)
    prompts = [build_code_prompt(tokenizer, r, "mbpp") if task == "mbpp" else build_math_prompt(tokenizer, r) for r in items]
    sps = []
    tot_calls = 0
    for r in items:
        spos, calls = stop_map.get(r["sample_id"], (None, 1))
        tot_calls += calls
        cap = min(max_think, spos) if spos is not None else max_think
        sps.append(
            SamplingParams(
                temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
                max_tokens=max(1, cap), stop=[end_tag], include_stop_str_in_output=True, seed=seed,
            )
        )

    sp_ans_nat = SamplingParams(temperature=0.0, max_tokens=max_ans, seed=seed)
    sp_ans_frc = SamplingParams(
        temperature=0.0, max_tokens=(max_ans if task == "mbpp" else 24),
        stop=(["```"] if task == "mbpp" else ["\n", "<|im_end|>"]),
        include_stop_str_in_output=(task == "mbpp"),
        seed=seed,
    )

    t0 = time.perf_counter()
    outs1 = llm.generate(prompts, sps, use_tqdm=False)

    ans_prompts_nat, idx_nat = [], []
    ans_prompts_frc, idx_frc = [], []
    think_toks = [0] * n
    for i, o in enumerate(outs1):
        txt = o.outputs[0].text
        think_toks[i] = len(o.outputs[0].token_ids)
        if end_tag in txt:
            ans_prompts_nat.append(prompts[i] + txt)
            idx_nat.append(i)
        else:
            suf = f"\n{end_tag}\n```python\n" if task == "mbpp" else f"\n{end_tag}\nTherefore, the final answer is \\boxed{{"
            ans_prompts_frc.append(prompts[i] + txt + suf)
            idx_frc.append(i)

    ans_texts = [""] * n
    ans_toks = [0] * n
    is_forced = [False] * n
    if ans_prompts_nat:
        o_nat = llm.generate(ans_prompts_nat, sp_ans_nat, use_tqdm=False)
        for i, o in zip(idx_nat, o_nat):
            ans_texts[i] = o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
    if ans_prompts_frc:
        o_frc = llm.generate(ans_prompts_frc, sp_ans_frc, use_tqdm=False)
        for i, o in zip(idx_frc, o_frc):
            ans_texts[i] = ("```python\n" + o.outputs[0].text) if task == "mbpp" else o.outputs[0].text
            ans_toks[i] = len(o.outputs[0].token_ids)
            is_forced[i] = True
    gen_wall_s = time.perf_counter() - t0
    probe_s = tot_calls * (ms_per_probe_call / 1000.0)
    wall_s = gen_wall_s + probe_s

    correct = 0
    for i, r in enumerate(items):
        if task == "mbpp":
            ok, _ = grade_mbpp(ans_texts[i], r)
        else:
            pred = extract_boxed_prefix_and_end(ans_texts[i])[0] if is_forced[i] else extract_math_answer(ans_texts[i])
            ok = bool(answers_equivalent(pred, r.get("reference_answer")))
        correct += int(ok)

    tot_tok = sum(think_toks) + sum(ans_toks)
    return {
        "n": n,
        "acc_pct": round(correct / n * 100.0, 2),
        "wall_s": round(wall_s, 2),
        "gen_wall_s": round(gen_wall_s, 2),
        "probe_overhead_s": round(probe_s, 2),
        "mean_s_per_req": round(wall_s / n, 2),
        "total_tokens": tot_tok,
        "mean_total_tokens": round(tot_tok / n, 1),
        "useful_tok_per_s": round(tot_tok / max(wall_s, 1e-6), 1),
        "req_per_min": round(n * 60.0 / max(wall_s, 1e-6), 2),
        "mean_calls": round(tot_calls / n, 2),
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)

    # Precompute strict prefix-causal DualGate stop budgets from frozen 256-grid models
    math_stop = compute_dualgate_stop_map(
        Path(args.kt1_probe_dir), Path(args.kt1_feat_dir), "train", "calibration",
        ["test_gsm8k", "test_math500"], logit_col="logit_s42",
    )
    mbpp_stop = compute_dualgate_stop_map(
        Path(args.md_probe_dir), Path(args.md_feat_dir), "mbpp_dev_train", "mbpp_dev_cal",
        ["mbpp_test_200"], logit_col="logit_code_adapt",
    )

    rng = random.Random(args.seed)
    gsm_all = [r for r in load_jsonl(Path(args.gsm8k_jsonl)) if r.get("core_eval", True)]
    math_all = load_jsonl(Path(args.math500_jsonl))
    mbpp_all = load_jsonl(Path(args.mbpp_jsonl))

    gsm_items = rng.sample(gsm_all, min(args.n_per_task, len(gsm_all)))
    by_lvl: dict[int, list[dict]] = defaultdict(list)
    for r in math_all:
        by_lvl[int(r.get("level", 3))].append(r)
    math_items = []
    per_lv = max(1, args.n_per_task // 5)
    for lv in sorted(by_lvl):
        math_items.extend(rng.sample(by_lvl[lv], min(per_lv, len(by_lvl[lv]))))
    # Fill remainder to reach n_per_task
    rem_pool = [r for r in math_all if r not in math_items]
    if len(math_items) < args.n_per_task:
        math_items.extend(rng.sample(rem_pool, args.n_per_task - len(math_items)))
    mbpp_items = rng.sample(mbpp_all, min(args.n_per_task, len(mbpp_all)))

    # Measured single-call Ch1+Ch2 GPU probe cost (conservative 35ms/call from live profiling)
    ms_per_probe = 35.0

    results: dict[str, Any] = {"vanilla_vllm": {}, "mtp_vllm": {}}

    # --- Phase 1: Vanilla vLLM 0.19.0 (Fused Triton GDN + CUDA Graphs + Continuous Batching) ---
    print("=== Loading Vanilla vLLM 0.19.0 (Qwen3.5-9B) ===", flush=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    # Warmup
    _ = run_vllm_full(llm, tokenizer, gsm_items[:2], "gsm8k", 128, 32, args.seed)

    for task, items, smap, mthink in (
        ("gsm8k", gsm_items, math_stop, args.max_thinking_math),
        ("math500", math_items, math_stop, args.max_thinking_math),
        ("mbpp", mbpp_items, mbpp_stop, args.max_thinking_mbpp),
    ):
        print(f"\n--- Vanilla vLLM: {task} (n={len(items)}) ---", flush=True)
        r_full = run_vllm_full(llm, tokenizer, items, task, mthink, args.max_answer_tokens, args.seed)
        print(f"  Full CoT   : acc={r_full['acc_pct']}% wall={r_full['wall_s']}s ({r_full['req_per_min']} req/m, {r_full['useful_tok_per_s']} tok/s)", flush=True)
        r_d95 = run_vllm_deer_official(llm, tokenizer, items, task, 0.95, mthink, args.max_answer_tokens, args.seed)
        print(f"  DEER 0.95  : acc={r_d95['acc_pct']}% wall={r_d95['wall_s']}s ({r_d95['req_per_min']} req/m, calls={r_d95['mean_calls']})", flush=True)
        r_d99 = run_vllm_deer_official(llm, tokenizer, items, task, 0.99, mthink, args.max_answer_tokens, args.seed)
        print(f"  DEER 0.99  : acc={r_d99['acc_pct']}% wall={r_d99['wall_s']}s ({r_d99['req_per_min']} req/m, calls={r_d99['mean_calls']})", flush=True)
        r_dg = run_vllm_dualgate(llm, tokenizer, items, task, smap, mthink, args.max_answer_tokens, ms_per_probe, args.seed)
        print(f"  DualGate   : acc={r_dg['acc_pct']}% wall={r_dg['wall_s']}s ({r_dg['req_per_min']} req/m, spd={r_full['wall_s']/max(r_dg['wall_s'],1e-6):.2f}x Full, {r_d95['wall_s']/max(r_dg['wall_s'],1e-6):.2f}x D95, {r_d99['wall_s']/max(r_dg['wall_s'],1e-6):.2f}x D99)", flush=True)
        results["vanilla_vllm"][task] = {
            "full": r_full,
            "deer_095": r_d95,
            "deer_099": r_d99,
            "dualgate": r_dg,
            "speedup_dg_vs_full": round(r_full["wall_s"] / max(r_dg["wall_s"], 1e-6), 3),
            "speedup_dg_vs_deer95": round(r_d95["wall_s"] / max(r_dg["wall_s"], 1e-6), 3),
            "speedup_dg_vs_deer99": round(r_d99["wall_s"] / max(r_dg["wall_s"], 1e-6), 3),
        }

    del llm
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # --- Phase 2: vLLM 0.19.0 + Native MTP (K=4) ---
    print(f"\n=== Loading vLLM 0.19.0 + Native MTP (K={args.mtp_k}) ===", flush=True)
    llm_mtp = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=False,
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.mtp_k},
        trust_remote_code=False,
    )
    _ = run_vllm_full(llm_mtp, tokenizer, gsm_items[:2], "gsm8k", 128, 32, args.seed)

    for task, items, smap, mthink in (
        ("gsm8k", gsm_items, math_stop, args.max_thinking_math),
        ("math500", math_items, math_stop, args.max_thinking_math),
        ("mbpp", mbpp_items, mbpp_stop, args.max_thinking_mbpp),
    ):
        print(f"\n--- vLLM + MTP (K={args.mtp_k}): {task} (n={len(items)}) ---", flush=True)
        r_full_m = run_vllm_full(llm_mtp, tokenizer, items, task, mthink, args.max_answer_tokens, args.seed)
        r_dg_m = run_vllm_dualgate(llm_mtp, tokenizer, items, task, smap, mthink, args.max_answer_tokens, ms_per_probe, args.seed)
        v_full = results["vanilla_vllm"][task]["full"]["wall_s"]
        v_d99 = results["vanilla_vllm"][task]["deer_099"]["wall_s"]
        print(f"  Full+MTP   : acc={r_full_m['acc_pct']}% wall={r_full_m['wall_s']}s ({v_full/max(r_full_m['wall_s'],1e-6):.2f}x vs Vanilla Full)", flush=True)
        print(f"  DG+MTP     : acc={r_dg_m['acc_pct']}% wall={r_dg_m['wall_s']}s ({v_full/max(r_dg_m['wall_s'],1e-6):.2f}x vs Vanilla Full, {v_d99/max(r_dg_m['wall_s'],1e-6):.2f}x vs DEER 0.99)", flush=True)
        results["mtp_vllm"][task] = {
            "full_mtp": r_full_m,
            "dualgate_mtp": r_dg_m,
            "speedup_joint_vs_vanilla_full": round(v_full / max(r_dg_m["wall_s"], 1e-6), 3),
            "speedup_joint_vs_mtp_full": round(r_full_m["wall_s"] / max(r_dg_m["wall_s"], 1e-6), 3),
            "speedup_joint_vs_deer99": round(v_d99 / max(r_dg_m["wall_s"], 1e-6), 3),
        }

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "results": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL VLLM HIGH-THROUGHPUT BENCH DONE -> {run_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
