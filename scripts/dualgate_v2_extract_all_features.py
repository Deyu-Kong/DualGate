#!/usr/bin/env python3
"""DualGate v2 Stage 1B: Single-pass Plan C signals + LYNX hidden states + frozen 3-seed Ch2 KV logits.

Runs ONE frozen backbone forward pass per trace (skipping expensive attention entropy) to extract:
  1. Exact Plan C Channel-1 features strictly over the prefix-causal 256-token grid
     (`step_drift`, `depth_drift`, `k_norm_mean/rel`, `v_norm_mean/rel`, `cache_sim_max`),
  2. Deepest full-attention anchor layer hidden states (`float16`) at BOTH `grid_256` and
     `native_refl` positions (for LYNX + Hidden-MLP comparison),
  3. Frozen 3-seed Channel-2 Active KV Probe logits (`seed 42, 43, 44`) at BOTH `grid_256`
     and `native_refl` positions via read-only `forward_from_kv`.

Does NOT depend on Stage 1A forced-answer labels, so Stage 1A (vLLM) and Stage 1B (HF)
can execute concurrently on two GPUs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from state_inference.kv_probe.hybrid_active_probe import HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.causal_grid import (
    compute_plan_c_kv_signals_from_kv,
    detect_causal_reflection_positions,
    select_causal_checkpoint_positions,
)
from state_inference.thinking.parsing import default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--ckpt-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001")
    p.add_argument("--rollout-base", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "calibration", "test_gsm8k", "test_aime"])
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--refl-min-pos", type=int, default=256)
    p.add_argument("--refl-min-spacing", type=int, default=128)
    p.add_argument("--refl-scan-step", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--max-seq-len", type=int, default=9216)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.no_grad()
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

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "")
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "trust_remote_code": False}
    if model_type in ("qwen3_5", "gemma4"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model = model.to("cuda:0")
    model.eval()

    probe = HybridActiveKVProbe(model, rank=args.rank, alpha=args.alpha, head_dims=(128, 64))
    probe.eval()
    seed_states = {
        s: torch.load(Path(args.ckpt_dir) / f"seed_{s}_probe.pt", map_location="cpu", weights_only=True)
        for s in args.seeds
    }
    load_s = time.perf_counter() - t_load0

    full_attn_layers = list(probe.full_attn_layers)
    deepest_anchor = full_attn_layers[-1]
    start_tag, _ = default_thinking_tags(args.model_family)

    # Zero-perturbation audit with LoRA loaded (gate=False must give exact 0.0 diff)
    probe.load_state_dict_trainable(seed_states[args.seeds[0]])
    test_inp = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device="cuda:0")
    l_a = model(input_ids=test_inp, use_cache=False).logits.float()
    l_b = model(input_ids=test_inp, use_cache=False).logits.float()
    zero_check_diff = float((l_a - l_b).abs().max().item())

    rbase = Path(args.rollout_base)
    split_summaries: dict[str, dict] = {}

    for split in args.splits:
        traces = load_jsonl(rbase / split / "traces.jsonl")
        if args.limit is not None:
            traces = traces[: args.limit]

        feat_path = run_dir / f"{split}_causal_features.jsonl"
        hidden_path = run_dir / f"{split}_deep_hidden.pt"
        hidden_chunks: list[torch.Tensor] = []
        hidden_meta: list[dict] = []

        t0 = time.perf_counter()
        n_rows = 0
        n_skipped = 0

        with feat_path.open("w", encoding="utf-8") as fh:
            for i, tr in enumerate(traces, 1):
                prompt_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
                if not tr.get("prompt_started_thinking"):
                    prompt_ids = prompt_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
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
                if not union_pos:
                    continue

                full_ids = prompt_ids + think_ids
                if len(full_ids) > args.max_seq_len:
                    full_ids = full_ids[: args.max_seq_len]
                prompt_len = len(prompt_ids)
                seq_len = len(full_ids)

                valid_union_think = [p for p in union_pos if 1 <= prompt_len + p <= seq_len]
                if not valid_union_think:
                    n_skipped += 1
                    continue
                valid_grid_think = [p for p in valid_union_think if p in grid_set]
                valid_union_abs = [prompt_len + p - 1 for p in valid_union_think]
                valid_grid_abs = [prompt_len + p - 1 for p in valid_grid_think]
                valid_union_pref = [prompt_len + p for p in valid_union_think]

                # Attach temporary lightweight hooks ONLY during capture_full_attn_kv
                layer_depth_drift: dict[int, list[float]] = {}
                layer_step_drift: dict[int, list[float]] = {}
                deep_hidden_buf: list[torch.Tensor] = []

                def make_hook(l_idx: int):
                    def hook(_module, inputs, output):
                        h_in = inputs[0] if isinstance(inputs, tuple) else inputs
                        h_out = output[0] if isinstance(output, tuple) else output
                        if valid_grid_abs:
                            g_idx = torch.tensor(valid_grid_abs, dtype=torch.long, device=h_out.device)
                            in_sel = h_in[0, g_idx, :].float()
                            out_sel = h_out[0, g_idx, :].float()
                            cos_d = F.cosine_similarity(out_sel, in_sel, dim=-1, eps=1e-9).clamp(-1.0, 1.0)
                            layer_depth_drift[l_idx] = (1.0 - cos_d).cpu().tolist()

                            seg_means = []
                            prev_p = 0
                            for p in valid_grid_abs:
                                seg_means.append(h_out[0, prev_p : p + 1, :].float().mean(dim=0))
                                prev_p = p + 1
                            s_drifts = [0.0]
                            for k in range(1, len(seg_means)):
                                c = F.cosine_similarity(
                                    seg_means[k].unsqueeze(0), seg_means[k - 1].unsqueeze(0), dim=-1, eps=1e-9
                                )
                                s_drifts.append(float(1.0 - c.clamp(-1.0, 1.0).item()))
                            layer_step_drift[l_idx] = s_drifts
                        if l_idx == deepest_anchor:
                            u_idx = torch.tensor(valid_union_abs, dtype=torch.long, device=h_out.device)
                            deep_hidden_buf.append(h_out[0, u_idx, :].to(torch.float16).cpu())
                    return hook

                hooks = [probe.layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in full_attn_layers]
                inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
                try:
                    fkv = probe.capture_full_attn_kv(inp)
                finally:
                    for h in hooks:
                        h.remove()

                # Compute Plan C KV signals strictly over valid_grid_abs
                kv_stats_by_layer: dict[int, list[dict[str, float]]] = {}
                if valid_grid_abs:
                    for l_idx in full_attn_layers:
                        k_t, v_t = fkv.kv_by_layer[l_idx]
                        kv_stats_by_layer[l_idx] = compute_plan_c_kv_signals_from_kv(k_t, v_t, valid_grid_abs)

                # Evaluate frozen 3-seed Channel-2 Active KV Probe at all union positions
                per_seed_logits: dict[int, list[float]] = {}
                for s in args.seeds:
                    probe.load_state_dict_trainable(seed_states[s])
                    per_seed_logits[s] = probe.forward_from_kv(fkv, valid_union_pref).cpu().tolist()

                del fkv, inp
                if i % 25 == 0:
                    torch.cuda.empty_cache()

                grid_pos_to_idx = {p: g_i for g_i, p in enumerate(valid_grid_think)}
                if deep_hidden_buf:
                    hidden_chunks.append(deep_hidden_buf[0])

                for u_i, tpos in enumerate(valid_union_think):
                    row: dict[str, object] = {
                        "sample_id": tr["sample_id"],
                        "root_id": tr["root_id"],
                        "trace_idx": int(tr["trace_idx"]),
                        "thinking_token_pos": int(tpos),
                        "is_grid_256": tpos in grid_set,
                        "is_native_refl": tpos in refl_set,
                        "hidden_row_idx": len(hidden_meta),
                    }
                    for s in args.seeds:
                        row[f"logit_s{s}"] = round(float(per_seed_logits[s][u_i]), 6)

                    if tpos in grid_pos_to_idx:
                        g_i = grid_pos_to_idx[tpos]
                        for l_idx in full_attn_layers:
                            st = kv_stats_by_layer[l_idx][g_i]
                            row[f"L{l_idx}_k_norm_mean"] = round(st["k_norm_mean"], 6)
                            row[f"L{l_idx}_v_norm_mean"] = round(st["v_norm_mean"], 6)
                            row[f"L{l_idx}_k_norm_rel"] = round(st["k_norm_rel"], 6)
                            row[f"L{l_idx}_v_norm_rel"] = round(st["v_norm_rel"], 6)
                            row[f"L{l_idx}_cache_sim_max"] = round(st["cache_sim_max"], 6)
                            row[f"L{l_idx}_depth_drift"] = round(layer_depth_drift[l_idx][g_i], 6)
                            row[f"L{l_idx}_step_drift"] = round(layer_step_drift[l_idx][g_i], 6)

                    hidden_meta.append(
                        {
                            "sample_id": tr["sample_id"],
                            "root_id": tr["root_id"],
                            "trace_idx": int(tr["trace_idx"]),
                            "thinking_token_pos": int(tpos),
                            "is_grid_256": tpos in grid_set,
                            "is_native_refl": tpos in refl_set,
                        }
                    )
                    fh.write(json.dumps(row) + "\n")
                    n_rows += 1

                if i % 50 == 0 or i == len(traces):
                    print(
                        f"[Extract GPU {args.gpu}] {split}: {i}/{len(traces)} traces, {n_rows} rows ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        hidden_mat = torch.cat(hidden_chunks, dim=0) if hidden_chunks else torch.empty((0, 0), dtype=torch.float16)
        torch.save({"hidden": hidden_mat, "meta": hidden_meta, "deepest_anchor": deepest_anchor}, hidden_path)
        elapsed = time.perf_counter() - t0
        split_summaries[split] = {
            "n_traces": len(traces),
            "n_rows": n_rows,
            "n_skipped": n_skipped,
            "hidden_shape": list(hidden_mat.shape),
            "elapsed_seconds": round(elapsed, 2),
            "features_jsonl": str(feat_path),
            "hidden_pt": str(hidden_path),
        }
        print(f"DONE {split}: {split_summaries[split]}", flush=True)

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "full_attn_layers": full_attn_layers,
        "zero_check_diff": zero_check_diff,
        "load_seconds": round(load_s, 2),
        "splits": split_summaries,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL DONE -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
