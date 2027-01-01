#!/usr/bin/env python3
"""DualGate v2 Stage 1A: Strictly prefix-causal vLLM forced-answer + logprob probing.

Reuses saved un-intervened Stage-A `traces.jsonl` and probes every trace at:
  1. Strict prefix-causal fixed-stride grid (`256, 512, 768, ...`, NO future-length subsampling)
  2. Strict prefix-causal native reflection anchors (`Wait`, `Alternatively`, `Hold on`, ...)
  3. Separate `cap_forced` record at final thinking position for unclosed traces (Full-Budget Ref)

Captures greedy forced answers AND exact token-level logprobs (`logprobs=1`) so a single vLLM
pass supplies ground-truth labels and trial confidence sequences for ALL 6 baseline families:
  Budget Forcing, Answer Convergence / Dynasor-CoT, DEER, CoDE-Stop, LYNX, OTV / Periodic / DualGate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.causal_grid import (
    detect_causal_reflection_positions,
    select_causal_checkpoint_positions,
)
from state_inference.thinking.parsing import (
    answers_equivalent,
    default_thinking_tags,
    extract_math_answer,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--rollout-base", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "calibration", "test_gsm8k", "test_aime"])
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--refl-min-pos", type=int, default=256)
    p.add_argument("--refl-min-spacing", type=int, default=128)
    p.add_argument("--refl-scan-step", type=int, default=32)
    p.add_argument("--trial-max-tokens", type=int, default=32)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    start_tag, end_tag = default_thinking_tags(args.model_family)

    t0 = time.perf_counter()
    max_model_len = 10240
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    load_s = time.perf_counter() - t0

    sp_trial = SamplingParams(
        temperature=0.0,
        max_tokens=args.trial_max_tokens,
        logprobs=1,
        stop=["\n", "<|im_end|>"],
        seed=42,
    )
    suffix_ids = tokenizer.encode(f"\n{end_tag}\nTherefore, the final answer is \\boxed{{", add_special_tokens=False)
    max_prompt_ids = max_model_len - args.trial_max_tokens - 8

    rbase = Path(args.rollout_base)
    summary_splits: dict[str, dict] = {}

    for split in args.splits:
        traces = load_jsonl(rbase / split / "traces.jsonl")
        if args.limit is not None:
            traces = traces[: args.limit]

        prompts: list[dict[str, list[int]]] = []
        meta: list[tuple[int, str, int]] = []  # (trace_i, kind: "ckpt"|"cap", pos)
        records: list[dict] = []

        for t_i, tr in enumerate(traces):
            prompt_prefix = tr["prompt_text"]
            if not tr.get("prompt_started_thinking"):
                prompt_prefix = prompt_prefix + f"{start_tag}\n"
            prompt_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False)
            think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
            n_think = len(think_ids)
            grid_pos = select_causal_checkpoint_positions(n_think, stride=args.stride)
            refl_pos = detect_causal_reflection_positions(
                think_ids,
                decode_fn,
                min_pos=args.refl_min_pos,
                min_spacing=args.refl_min_spacing,
                scan_step=args.refl_scan_step,
            )
            grid_set = set(grid_pos)
            refl_set = set(refl_pos)
            union_pos = sorted(grid_set | refl_set)

            ckpts_map: dict[int, dict] = {}
            for pos in union_pos:
                tok_seq = prompt_ids + think_ids[:pos] + suffix_ids
                if len(tok_seq) > max_prompt_ids:
                    tok_seq = tok_seq[:max_prompt_ids]
                prompts.append({"prompt_token_ids": tok_seq})
                meta.append((t_i, "ckpt", pos))
                ckpts_map[pos] = {
                    "thinking_token_pos": pos,
                    "is_grid_256": pos in grid_set,
                    "is_native_refl": pos in refl_set,
                }

            # For unclosed traces, also probe final thinking position separately for Full-Budget Ref
            need_cap = (not bool(tr.get("has_end_tag"))) and (n_think > 0) and (n_think not in ckpts_map)
            if need_cap:
                tok_seq = prompt_ids + think_ids + suffix_ids
                if len(tok_seq) > max_prompt_ids:
                    tok_seq = tok_seq[:max_prompt_ids]
                prompts.append({"prompt_token_ids": tok_seq})
                meta.append((t_i, "cap", n_think))

            records.append(
                {
                    "sample_id": tr["sample_id"],
                    "root_id": tr["root_id"],
                    "dataset": tr.get("dataset"),
                    "level": tr.get("level"),
                    "trace_idx": int(tr["trace_idx"]),
                    "has_end_tag": bool(tr.get("has_end_tag")),
                    "thinking_tokens": int(n_think),
                    "recorded_thinking_tokens": int(tr.get("thinking_tokens", n_think)),
                    "answer_tokens": int(tr.get("answer_tokens", 0)),
                    "reference_answer": tr.get("reference_answer"),
                    "final_answer": tr.get("final_answer"),
                    "final_answer_correct": bool(tr.get("final_answer_correct")),
                    "ckpts_map": ckpts_map,
                    "cap_forced": None,
                }
            )

        print(
            f"[vLLM Causal Probe GPU {args.gpu}] split={split} traces={len(records)} prompts={len(prompts)}",
            flush=True,
        )
        t_gen = time.perf_counter()
        outs = llm.generate(prompts, sp_trial)
        gen_s = time.perf_counter() - t_gen

        for (t_i, kind, pos), req_out in zip(meta, outs):
            cand = req_out.outputs[0]
            ans_str, end_char = extract_boxed_prefix_and_len(cand.text)
            lps: list[float] = []
            tok_probs: list[float] = []
            if cand.logprobs:
                char_acc = 0
                for tok_id, lp_dict in zip(cand.token_ids, cand.logprobs):
                    if lp_dict and tok_id in lp_dict:
                        lp_val = float(lp_dict[tok_id].logprob)
                        tok_txt = lp_dict[tok_id].decoded_token or ""
                        lps.append(lp_val)
                        tok_probs.append(math.exp(lp_val))
                        char_acc += len(tok_txt)
                        if "}" in tok_txt or char_acc >= end_char:
                            break
            geom_conf = float(math.exp(sum(lps) / len(lps))) if lps else 0.0
            min_prob = float(min(tok_probs)) if tok_probs else 0.0
            rec = records[t_i]
            corr = int(answers_equivalent(ans_str, rec["reference_answer"]))
            payload = {
                "probe_text": cand.text,
                "probe_answer": ans_str,
                "y_ckpt_corr": corr,
                "trial_conf": round(geom_conf, 6),
                "trial_min_prob": round(min_prob, 6),
                "trial_gen_tokens": int(len(cand.token_ids)),
                "trial_tokens_with_fmt": int(len(cand.token_ids)) + 8,
            }
            if kind == "ckpt":
                rec["ckpts_map"][pos].update(payload)
            else:
                rec["cap_forced"] = {"thinking_token_pos": pos, **payload}

        out_path = run_dir / f"{split}_causal_labels.jsonl"
        n_grid_tot = 0
        n_refl_tot = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                ckpts_map = rec.pop("ckpts_map")
                ckpts = [ckpts_map[p] for p in sorted(ckpts_map.keys())]
                # If unclosed and n_think was already on grid/refl, mirror it to cap_forced
                if (not rec["has_end_tag"]) and rec["cap_forced"] is None and rec["thinking_tokens"] in ckpts_map:
                    rec["cap_forced"] = dict(ckpts_map[rec["thinking_tokens"]])

                # Compute strict causal-256 y_stable (only over grid_256 points, for Gate 1 training)
                grid_ckpts = [c for c in ckpts if c["is_grid_256"]]
                anchor = rec["final_answer"] if rec["has_end_tag"] else (
                    rec["cap_forced"]["probe_answer"] if rec["cap_forced"] else (
                        grid_ckpts[-1]["probe_answer"] if grid_ckpts else None
                    )
                )
                ok = True
                for i in range(len(grid_ckpts) - 1, -1, -1):
                    if ok and answers_equivalent(grid_ckpts[i].get("probe_answer"), anchor):
                        grid_ckpts[i]["y_stable_256"] = 1
                    else:
                        ok = False
                        grid_ckpts[i]["y_stable_256"] = 0

                rec["checkpoints"] = ckpts
                n_grid_tot += len(grid_ckpts)
                n_refl_tot += sum(1 for c in ckpts if c["is_native_refl"])
                fh.write(json.dumps(rec) + "\n")

        summary_splits[split] = {
            "n_traces": len(records),
            "n_prompts": len(prompts),
            "n_grid_256": n_grid_tot,
            "n_native_refl": n_refl_tot,
            "gen_seconds": round(gen_s, 2),
            "ms_per_prompt": round(gen_s * 1000.0 / max(len(prompts), 1), 2),
            "output_jsonl": str(out_path),
        }
        print(f"DONE {split}: {summary_splits[split]}", flush=True)

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "load_seconds": round(load_s, 2),
        "splits": summary_splits,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL DONE -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
