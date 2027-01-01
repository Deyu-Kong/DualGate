#!/usr/bin/env python3
"""
DualGate v2 Cross-Scale Experiment (Qwen4-35B-A3B, 30 GDN + 10 QSA + PLE MoE):
Stage 1: Full Rollout Generation + Strict Prefix-Causal 256-Grid & Native-Reflection Probing.

Runs in a SINGLE model load on Dual-GPU (0, 3) using Qwen4PipelinedDecoder
(~1,000-1,300 tok/s aggregate) across 6 splits (zero test leakage):
  - train (350 math)
  - calibration (150 math)
  - test_gsm8k (200 math)
  - test_math500 (500 math)
  - test_aime (60 math)
  - livecodebench_v5 (78 competitive programming)

Outputs exact `dualgate_v2_eval_6families.py`-compatible JSONL schemas plus full
latency & throughput telemetry in manifest.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import torch

# Make sure repo src & scripts are importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import qwen4_turbo_engine as eng
from state_inference.thinking.causal_grid import (
    detect_causal_reflection_positions,
    select_causal_checkpoint_positions,
)
from state_inference.thinking.parsing import answers_equivalent, extract_math_answer

EOS_IDS = (248046, 248044)
END_THINK_TAG = "</think>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--reasoning-effort", default="xhigh", choices=("low", "high", "xhigh"))
    p.add_argument("--mb-size", type=int, default=20, help="Micro-batch size per pipeline slot (total B = 2*mb)")
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-new-math", type=int, default=3584)
    p.add_argument("--max-new-lcb", type=int, default=3200)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--refl-min-pos", type=int, default=256)
    p.add_argument("--refl-min-spacing", type=int, default=128)
    p.add_argument("--refl-scan-step", type=int, default=32)
    p.add_argument("--math-trial-tokens", type=int, default=24)
    p.add_argument("--lcb-trial-tokens", type=int, default=512)
    p.add_argument("--deer-code-conf-tokens", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gsm8k-limit", type=int, default=200)
    p.add_argument("--grade-workers", type=int, default=8)
    p.add_argument("--splits", nargs="+", default=["train", "calibration", "test_gsm8k", "test_math500", "test_aime", "livecodebench_v5"])
    p.add_argument("--output-root", default="results/runs/dualgate-v2")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[:limit] if limit is not None else rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extract_boxed_prefix_and_len(text: str) -> tuple[str | None, int]:
    depth = 1
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                cand = text[:i].strip()
                return (cand if cand else None), i
    return extract_math_answer(text), len(text)


def extract_python_code(text: str, started_with_fence: bool = False) -> str:
    if started_with_fence:
        if "```" in text:
            return text.split("```", 1)[0].strip()
        return text.strip()
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    if "```python" in text:
        return text.split("```python", 1)[1].strip()
    return text.strip()


def grade_lcb(rec: dict, raw_answer: str, *, started_with_fence: bool = False) -> tuple[int, str]:
    code = extract_python_code(raw_answer, started_with_fence=started_with_fence)
    if not code:
        return 0, "empty"
    tests = rec.get("test_cases") or []
    if not tests:
        return 0, "no_tests"
    for tc in tests:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                input=str(tc["input"]),
                capture_output=True,
                text=True,
                timeout=2.5,
            )
            if proc.returncode != 0:
                return 0, "runtime_err"
            got = [l.rstrip() for l in proc.stdout.strip().splitlines()]
            exp = [l.rstrip() for l in str(tc["output"]).strip().splitlines()]
            if got != exp:
                return 0, "wrong_output"
        except Exception:
            return 0, "timeout"
    return 1, "pass"


def build_prompt_text(tok, rec: dict, task_type: str, reasoning_effort: str) -> str:
    if task_type == "livecodebench":
        starter = f"\n\nStarter code:\n```python\n{rec['starter_code']}\n```" if rec.get("starter_code") else ""
        user_msg = (
            "Solve the following competitive programming problem in Python 3. "
            "Read from standard input (stdin) and write to stdout. "
            "Provide ONLY your complete executable Python solution inside a ```python code block.\n\n"
            + rec["question"]
            + starter
        )
    else:
        user_msg = rec["question"] + "\n\nPut your final answer in \\boxed{}."
    return tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )


def pad_token_id_batch(id_lists: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    max_l = max(len(x) for x in id_lists)
    B = len(id_lists)
    input_ids = torch.full((B, max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, max_l), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        L = len(seq)
        input_ids[i, max_l - L:] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, max_l - L:] = 1
    return {"input_ids": input_ids.to("cuda:0"), "attention_mask": attn_mask.to("cuda:0")}


def run_pipelined_id_prompts(
    pipe: eng.Qwen4PipelinedDecoder,
    prompt_id_lists: list[list[int]],
    pad_id: int,
    max_new_tokens: int,
    *,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    return_probs: bool = False,
    desc: str = "",
) -> tuple[list[list[int]], list[list[float]] | None, dict[str, Any]]:
    """Length-sorted 2-microbatch pipelined batch generator with exact timing & throughput stats."""
    N = len(prompt_id_lists)
    if N == 0:
        return [], ([] if return_probs else None), {"n": 0, "wall_s": 0.0, "total_gen_tokens": 0, "agg_tok_per_s": 0.0}

    mb = pipe.mb_size
    chunk = 2 * mb
    order = sorted(range(N), key=lambda i: len(prompt_id_lists[i]))

    out_ids: list[list[int]] = [[] for _ in range(N)]
    out_probs: list[list[float]] | None = ([[] for _ in range(N)] if return_probs else None)

    t_wall0 = time.perf_counter()
    tot_prefill_s = 0.0
    tot_decode_s = 0.0
    tot_raw_gen_tokens = 0
    tot_useful_gen_tokens = 0

    for start in range(0, N, chunk):
        idxs = order[start:start + chunk]
        real_n = len(idxs)
        # Pad chunk to exact 2*mb by repeating last prompt if tail batch is smaller
        padded_idxs = idxs + [idxs[-1]] * (chunk - real_n)
        mb0_ids = [prompt_id_lists[i] for i in padded_idxs[:mb]]
        mb1_ids = [prompt_id_lists[i] for i in padded_idxs[mb:]]
        inp0 = pad_token_id_batch(mb0_ids, pad_id)
        inp1 = pad_token_id_batch(mb1_ids, pad_id)

        g0, g1, pr0, pr1, t_pf, t_dc = pipe.generate_pipelined_batch(
            inp0, inp1,
            max_new_tokens=max_new_tokens,
            eos_token_ids=EOS_IDS,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed + start,
            return_probs=return_probs,
            stop_check_interval=8 if max_new_tokens > 32 else 4,
        )
        tot_prefill_s += t_pf
        tot_decode_s += t_dc
        tot_raw_gen_tokens += real_n * g0.shape[1]

        combined_g = torch.cat([g0, g1], dim=0)
        combined_p = torch.cat([pr0, pr1], dim=0) if return_probs else None
        for local_i in range(real_n):
            orig_i = idxs[local_i]
            seq_toks = combined_g[local_i].tolist()
            # Truncate at first EOS
            cut = len(seq_toks)
            for pos_t, tid in enumerate(seq_toks):
                if tid in EOS_IDS:
                    cut = pos_t
                    break
            out_ids[orig_i] = seq_toks[:cut]
            tot_useful_gen_tokens += cut
            if return_probs and out_probs is not None:
                out_probs[orig_i] = [float(x) for x in combined_p[local_i, :cut].tolist()]

        if ((start // chunk) % 3 == 0) or (start + chunk >= N):
            elapsed = time.perf_counter() - t_wall0
            print(
                f"  [{desc}] {min(start + chunk, N)}/{N} done | wall={elapsed:.1f}s "
                f"| raw_agg={tot_raw_gen_tokens / max(elapsed, 1e-6):.1f} tok/s "
                f"| useful_agg={tot_useful_gen_tokens / max(elapsed, 1e-6):.1f} tok/s",
                flush=True,
            )

    wall_s = time.perf_counter() - t_wall0
    stats = {
        "n_prompts": N,
        "wall_s": round(wall_s, 2),
        "prefill_s": round(tot_prefill_s, 2),
        "decode_s": round(tot_decode_s, 2),
        "raw_gen_tokens": int(tot_raw_gen_tokens),
        "useful_gen_tokens": int(tot_useful_gen_tokens),
        "raw_agg_tok_per_s": round(tot_raw_gen_tokens / max(wall_s, 1e-6), 1),
        "useful_agg_tok_per_s": round(tot_useful_gen_tokens / max(wall_s, 1e-6), 1),
    }
    return out_ids, out_probs, stats


def split_spec(name: str, gsm8k_limit: int) -> tuple[Path, str, int | None]:
    if name == "train":
        return REPO_ROOT / "data/ch3/train.jsonl", "math", None
    if name == "calibration":
        return REPO_ROOT / "data/ch3/calibration.jsonl", "math", None
    if name == "test_gsm8k":
        return REPO_ROOT / "data/ch3/test_gsm8k.jsonl", "math", gsm8k_limit
    if name == "test_math500":
        return REPO_ROOT / "data/ch3/test_math500.jsonl", "math", None
    if name == "test_aime":
        return REPO_ROOT / "data/ch3/test_aime.jsonl", "math", None
    if name == "livecodebench_v5":
        return REPO_ROOT / "data/dualgate_v2/livecodebench_v5_120.jsonl", "livecodebench", None
    raise ValueError(f"Unknown split: {name}")


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat()
    rollout_dir = REPO_ROOT / args.output_root / "qwen4-35b-a3b-rollouts"
    probe_dir = REPO_ROOT / args.output_root / "qwen4-35b-a3b-causal-probe"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Qwen4-Stage1] Loading Qwen4-35B-A3B on Dual-GPU (mb_size={args.mb_size}, max_len={args.max_len}, effort={args.reasoning_effort})...", flush=True)
    t_load0 = time.perf_counter()
    model, tok = eng.load_qwen4_dual_gpu(args.model)
    pipe = eng.Qwen4PipelinedDecoder(model, mb_size=args.mb_size, max_len=args.max_len)
    load_s = time.perf_counter() - t_load0
    print(f"[Qwen4-Stage1] Pipelined CUDA Graph engine ready in {load_s:.1f}s (2x{args.mb_size}={2*args.mb_size} batch)!", flush=True)

    pad_id = tok.pad_token_id
    end_think_id = tok.encode(END_THINK_TAG, add_special_tokens=False)[0]
    math_suffix_ids = tok.encode(f"\n{END_THINK_TAG}\nTherefore, the final answer is \\boxed{{", add_special_tokens=False)
    lcb_suffix_ids = tok.encode(f"\n{END_THINK_TAG}\n```python\n", add_special_tokens=False)
    decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=False)

    manifest: dict[str, Any] = {
        "experiment_id": "qwen4-35b-a3b-stage1-rollouts-and-probe",
        "started_at": started,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "mb_size": args.mb_size,
        "total_batch_size": 2 * args.mb_size,
        "max_len": args.max_len,
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed},
        "load_seconds": round(load_s, 2),
        "splits": {},
    }

    for split in args.splits:
        data_path, task_type, lim = split_spec(split, args.gsm8k_limit)
        records = load_jsonl(data_path, limit=lim)
        trace_path = rollout_dir / f"{split}_traces.jsonl"
        probe_path = probe_dir / f"{split}_causal_labels.jsonl"

        # ------------------------------------------------------------------
        # Stage 1A: Full Rollouts
        # ------------------------------------------------------------------
        if trace_path.exists() and not args.overwrite:
            print(f"\n=== [{split}] Loading existing rollouts from {trace_path.name} ===", flush=True)
            traces = load_jsonl(trace_path)
            stage_a_stats = {"reused": True, "n_prompts": len(traces)}
        else:
            print(f"\n=== [{split}] Stage 1A: Generating {len(records)} rollouts (task={task_type}) ===", flush=True)
            prompt_texts = [build_prompt_text(tok, r, task_type, args.reasoning_effort) for r in records]
            prompt_id_lists = [tok.encode(pt, add_special_tokens=False) for pt in prompt_texts]
            max_new = args.max_new_lcb if task_type == "livecodebench" else args.max_new_math

            gen_id_lists, _, stage_a_stats = run_pipelined_id_prompts(
                pipe, prompt_id_lists, pad_id, max_new,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                return_probs=False,
                desc=f"{split}:rollout",
            )

            # Parse & grade rollouts
            traces = []
            lcb_grade_jobs = []
            for idx, (rec, pt, p_ids, g_ids) in enumerate(zip(records, prompt_texts, prompt_id_lists, gen_id_lists)):
                if end_think_id in g_ids:
                    e_pos = g_ids.index(end_think_id)
                    think_ids = g_ids[:e_pos]
                    ans_ids = g_ids[e_pos + 1:]
                    has_end = True
                else:
                    think_ids = g_ids
                    ans_ids = []
                    has_end = False

                think_text = tok.decode(think_ids, skip_special_tokens=False)
                ans_text = tok.decode(ans_ids, skip_special_tokens=True)

                if task_type == "math":
                    pred_ans = extract_math_answer(ans_text) if has_end else extract_math_answer(think_text)
                    ref_ans = str(rec.get("reference_answer", ""))
                    corr = bool(pred_ans is not None and answers_equivalent(pred_ans, ref_ans))
                else:
                    pred_ans = None
                    ref_ans = ""
                    corr = False
                    lcb_grade_jobs.append((idx, rec, ans_text if has_end else think_text))

                traces.append({
                    "sample_id": rec.get("sample_id", f"{split}:{idx}"),
                    "root_id": rec.get("root_id", rec.get("sample_id", f"{split}:{idx}")),
                    "dataset": rec.get("dataset", split),
                    "task_type": task_type,
                    "level": rec.get("level", rec.get("difficulty", 1)),
                    "trace_idx": 0,
                    "prompt_text": pt,
                    "prompt_started_thinking": True,
                    "prompt_token_ids": p_ids,
                    "thinking_token_ids": think_ids,
                    "answer_token_ids": ans_ids,
                    "thinking_text": think_text,
                    "answer_text": ans_text,
                    "has_end_tag": has_end,
                    "thinking_tokens": len(think_ids),
                    "answer_tokens": len(ans_ids),
                    "reference_answer": ref_ans,
                    "final_answer": pred_ans,
                    "final_answer_correct": corr,
                })

            if task_type == "livecodebench" and lcb_grade_jobs:
                print(f"  [{split}] Grading {len(lcb_grade_jobs)} LiveCodeBench-v5 solutions with {args.grade_workers} workers...", flush=True)
                def _g_job(item):
                    ii, r, ans_t = item
                    ok, status = grade_lcb(r, ans_t, started_with_fence=False)
                    return ii, ok, status
                with ThreadPoolExecutor(max_workers=args.grade_workers) as ex:
                    for ii, ok, status in ex.map(_g_job, lcb_grade_jobs):
                        traces[ii]["final_answer_correct"] = bool(ok)
                        traces[ii]["final_answer"] = status

            write_jsonl(trace_path, traces)

        acc = 100.0 * sum(1 for t in traces if t["final_answer_correct"]) / max(len(traces), 1)
        mean_th = sum(t["thinking_tokens"] for t in traces) / max(len(traces), 1)
        closed_pct = 100.0 * sum(1 for t in traces if t["has_end_tag"]) / max(len(traces), 1)
        print(f"  [{split}] Rollouts summary: n={len(traces)} | acc={acc:.2f}% | mean_think={mean_th:.1f} tok | closed={closed_pct:.1f}%", flush=True)

        # ------------------------------------------------------------------
        # Stage 1B: Strict Prefix-Causal 256-Grid + Native Reflection Probes
        # ------------------------------------------------------------------
        if probe_path.exists() and not args.overwrite:
            print(f"  [{split}] Causal probe labels already exist at {probe_path.name}, skipping.", flush=True)
            manifest["splits"][split] = {
                "n_traces": len(traces),
                "acc_pct": round(acc, 2),
                "mean_think_tokens": round(mean_th, 1),
                "closed_pct": round(closed_pct, 1),
                "stage_a": stage_a_stats,
                "stage_b": {"reused": True},
            }
            continue

        suffix_ids = lcb_suffix_ids if task_type == "livecodebench" else math_suffix_ids
        trial_max = args.lcb_trial_tokens if task_type == "livecodebench" else args.math_trial_tokens
        max_prompt_ids = args.max_len - trial_max - 8

        probe_prompt_ids: list[list[int]] = []
        meta_list: list[tuple[int, int, bool, bool, bool]] = []  # (trace_i, pos, is_grid, is_refl, is_cap)
        n_grid_tot = 0
        n_refl_tot = 0

        for ti, tr in enumerate(traces):
            p_ids = tr["prompt_token_ids"]
            think_ids = tr["thinking_token_ids"]
            th_len = len(think_ids)
            grid_pos = select_causal_checkpoint_positions(th_len, stride=args.stride)
            refl_pos = detect_causal_reflection_positions(
                think_ids, decode_fn,
                min_pos=args.refl_min_pos,
                min_spacing=args.refl_min_spacing,
                scan_step=args.refl_scan_step,
            )
            g_set = set(grid_pos)
            r_set = set(refl_pos)
            n_grid_tot += len(g_set)
            n_refl_tot += len(r_set)
            all_pos = sorted(g_set | r_set)
            for pos in all_pos:
                seq = p_ids + think_ids[:pos] + suffix_ids
                if len(seq) <= max_prompt_ids:
                    probe_prompt_ids.append(seq)
                    meta_list.append((ti, pos, pos in g_set, pos in r_set, False))

            # If thinking hit cap without closing, also probe forced answer at end of thinking
            if not tr["has_end_tag"] and th_len > 0:
                seq = p_ids + think_ids + suffix_ids
                if len(seq) > max_prompt_ids:
                    seq = seq[:max_prompt_ids]
                probe_prompt_ids.append(seq)
                meta_list.append((ti, th_len, False, False, True))

        print(
            f"=== [{split}] Stage 1B: Causal Probing {len(probe_prompt_ids)} checkpoints "
            f"(grid_256={n_grid_tot}, native_refl={n_refl_tot}, trial_max={trial_max}) ===",
            flush=True,
        )
        p_gen_ids, p_gen_probs, stage_b_stats = run_pipelined_id_prompts(
            pipe, probe_prompt_ids, pad_id, trial_max,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            seed=args.seed,
            return_probs=True,
            desc=f"{split}:probe",
        )

        # Assemble per-trace causal label records
        ckpts_by_trace: list[list[dict]] = [[] for _ in range(len(traces))]
        cap_by_trace: list[dict | None] = [None for _ in range(len(traces))]
        lcb_probe_grade_jobs = []

        for idx_p, (ti, pos, is_g, is_r, is_cap) in enumerate(meta_list):
            g_ids = p_gen_ids[idx_p]
            g_probs = p_gen_probs[idx_p] if p_gen_probs is not None else []
            raw_txt = tok.decode(g_ids, skip_special_tokens=True)

            if task_type == "math":
                pred_ans, end_char = extract_boxed_prefix_and_len(raw_txt)
                # Compute DEER geometric-mean confidence over tokens up to closing brace
                if end_char < len(raw_txt) and end_char > 0:
                    prefix_tok_len = max(1, len(tok.encode(raw_txt[:end_char], add_special_tokens=False)))
                    used_probs = g_probs[:min(prefix_tok_len, len(g_probs))]
                else:
                    used_probs = g_probs
                if used_probs:
                    geom_conf = math.exp(sum(math.log(max(p, 1e-12)) for p in used_probs) / len(used_probs))
                    min_prob = min(used_probs)
                else:
                    geom_conf = 0.0
                    min_prob = 0.0
                corr = int(pred_ans is not None and answers_equivalent(pred_ans, traces[ti]["reference_answer"]))
                entry = {
                    "thinking_token_pos": pos,
                    "is_grid_256": is_g,
                    "is_native_refl": is_r,
                    "probe_text": raw_txt[:120],
                    "probe_answer": pred_ans,
                    "y_ckpt_corr": corr,
                    "trial_conf": round(geom_conf, 6),
                    "trial_min_prob": round(min_prob, 6),
                    "trial_gen_tokens": len(g_ids),
                    "trial_tokens_with_fmt": len(g_ids) + len(math_suffix_ids),
                }
            else:
                used_probs = g_probs[:args.deer_code_conf_tokens]
                if used_probs:
                    geom_conf = math.exp(sum(math.log(max(p, 1e-12)) for p in used_probs) / len(used_probs))
                    min_prob = min(used_probs)
                else:
                    geom_conf = 0.0
                    min_prob = 0.0
                entry = {
                    "thinking_token_pos": pos,
                    "is_grid_256": is_g,
                    "is_native_refl": is_r,
                    "probe_text": raw_txt[:160],
                    "probe_answer": None,
                    "y_ckpt_corr": 0,
                    "trial_conf": round(geom_conf, 6),
                    "trial_min_prob": round(min_prob, 6),
                    "trial_gen_tokens": len(g_ids),
                    "trial_tokens_with_fmt": len(g_ids) + len(lcb_suffix_ids),
                }
                lcb_probe_grade_jobs.append((entry, records[ti], raw_txt))

            if is_cap:
                cap_by_trace[ti] = entry
            else:
                ckpts_by_trace[ti].append(entry)

        if task_type == "livecodebench" and lcb_probe_grade_jobs:
            print(f"  [{split}] Grading {len(lcb_probe_grade_jobs)} LiveCodeBench-v5 probe checkpoints...", flush=True)
            def _gp_job(item):
                ent, r, rtxt = item
                ok, status = grade_lcb(r, rtxt, started_with_fence=True)
                return ent, ok, status
            with ThreadPoolExecutor(max_workers=args.grade_workers) as ex:
                for ent, ok, status in ex.map(_gp_job, lcb_probe_grade_jobs):
                    ent["y_ckpt_corr"] = int(ok)
                    ent["probe_answer"] = status

        # Compute y_stable_256 (whether current & next grid-256 checkpoint match)
        causal_rows = []
        for ti, tr in enumerate(traces):
            cks = sorted(ckpts_by_trace[ti], key=lambda x: x["thinking_token_pos"])
            grid_cks = [c for c in cks if c["is_grid_256"]]
            for j, c in enumerate(grid_cks):
                if j + 1 < len(grid_cks):
                    c["y_stable_256"] = int(
                        c["y_ckpt_corr"] == grid_cks[j + 1]["y_ckpt_corr"]
                        and c["probe_answer"] is not None
                        and c["probe_answer"] == grid_cks[j + 1]["probe_answer"]
                    )
                else:
                    c["y_stable_256"] = int(c["y_ckpt_corr"] == int(tr["final_answer_correct"]))
            for c in cks:
                c.setdefault("y_stable_256", 0)

            causal_rows.append({
                "sample_id": tr["sample_id"],
                "root_id": tr["root_id"],
                "dataset": tr["dataset"],
                "level": tr["level"],
                "trace_idx": tr["trace_idx"],
                "has_end_tag": tr["has_end_tag"],
                "thinking_tokens": tr["thinking_tokens"],
                "recorded_thinking_tokens": tr["thinking_tokens"],
                "answer_tokens": tr["answer_tokens"],
                "reference_answer": tr["reference_answer"],
                "final_answer": tr["final_answer"],
                "final_answer_correct": tr["final_answer_correct"],
                "cap_forced": cap_by_trace[ti],
                "checkpoints": cks,
            })

        write_jsonl(probe_path, causal_rows)
        manifest["splits"][split] = {
            "n_traces": len(traces),
            "acc_pct": round(acc, 2),
            "mean_think_tokens": round(mean_th, 1),
            "closed_pct": round(closed_pct, 1),
            "n_probe_prompts": len(probe_prompt_ids),
            "n_grid_256": n_grid_tot,
            "n_native_refl": n_refl_tot,
            "stage_a": stage_a_stats,
            "stage_b": stage_b_stats,
        }
        (probe_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    (probe_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Qwen4-Stage1] ALL SPLITS COMPLETE! Saved manifest to {probe_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
