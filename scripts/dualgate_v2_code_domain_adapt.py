#!/usr/bin/env python3
"""DualGate v2 Lightweight Code Domain Adaptation (1.99M Gated LoRA) + Zero-Shot vs Adapted Scoring.

Starting from the frozen math-trained Channel-2 Active KV Probe (`seed_42_probe.pt`),
fine-tunes ONLY the 1.99M gated LoRA + MLP head on `mbpp_dev_train` (120 disjoint code tasks)
with validation selection on `mbpp_dev_cal` (40 disjoint code tasks), while keeping the
entire Qwen3.5-9B backbone frozen and bit-exact zero-perturbed (`gate=False`).

Then scores ALL target splits (`mbpp_dev_cal`, `mbpp_test_200`, `humaneval_164`,
`livecodebench_v5_120`, and optionally `mmlu_pro_300`) with BOTH:
  - `logit_math_zs` (frozen math seed-42 probe, zero-shot), and
  - `logit_code_adapt` (lightweight code-adapted 1.99M probe),
plus Plan C Channel-1 features and deepest hidden states (for LYNX) in ONE pass!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

from state_inference.kv_probe.hybrid_active_probe import HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.causal_grid import compute_plan_c_kv_signals_from_kv
from state_inference.thinking.parsing import default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--math-ckpt", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001/seed_42_probe.pt")
    p.add_argument("--rollout-dir", required=True, help="Output dir of dualgate_v2_multidomain_causal_vllm.py")
    p.add_argument("--train-split", default="mbpp_dev_train")
    p.add_argument("--cal-split", default="mbpp_dev_cal")
    p.add_argument("--eval-splits", nargs="+", default=["mbpp_dev_train", "mbpp_dev_cal", "mbpp_test_200", "humaneval_164", "livecodebench_v5_120", "mmlu_pro_300"])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--skip-train-ckpt", default=None, help="Skip training and load pre-adapted probe checkpoint")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/dualgate-v2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_items(rollout_dir: Path, split: str, tokenizer, max_seq_len: int) -> list[dict]:
    traces = load_jsonl(rollout_dir / split / "traces.jsonl")
    labels = load_jsonl(rollout_dir / f"{split}_causal_labels.jsonl")
    tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}
    start_tag, _ = default_thinking_tags("qwen3")
    items = []
    for lb in labels:
        ckpts = lb.get("checkpoints") or []
        if not ckpts:
            continue
        tr = tmap[(lb["sample_id"], int(lb["trace_idx"]))]
        p_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
        if not tr.get("prompt_started_thinking"):
            p_ids = p_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
        think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
        full_ids = (p_ids + think_ids)[:max_seq_len]
        prompt_len = len(p_ids)
        seq_len = len(full_ids)
        valid_ckpts = [c for c in ckpts if 1 <= prompt_len + int(c["thinking_token_pos"]) <= seq_len]
        if not valid_ckpts:
            continue
        items.append({"tr": tr, "lb": lb, "full_ids": full_ids, "prompt_len": prompt_len, "ckpts": valid_ckpts})
    return items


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

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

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
    math_state = torch.load(Path(args.math_ckpt), map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(math_state)
    full_attn_layers = list(probe.full_attn_layers)
    deepest_anchor = full_attn_layers[-1]

    rdir = Path(args.rollout_dir)
    if args.skip_train_ckpt:
        best_state = torch.load(Path(args.skip_train_ckpt), map_location="cpu", weights_only=True)
        zs_auroc, best_auroc, adapt_seconds = 0.0, 0.0, 0.0
        print(f"Skipping training; loaded adapted ckpt {args.skip_train_ckpt}", flush=True)
    else:
        tr_items = prepare_items(rdir, args.train_split, tokenizer, args.max_seq_len)
        cal_items = prepare_items(rdir, args.cal_split, tokenizer, args.max_seq_len)
        print(f"Code adapt data: train={len(tr_items)} traces, cal={len(cal_items)} traces", flush=True)

        # Pre-cache frozen full-attention KV tensors in CPU RAM once for ultra-fast multi-epoch adaptation
        t_cache0 = time.perf_counter()
        tr_cache = []
        pos_cnt, neg_cnt = 0, 0
        with torch.no_grad():
            for it in tr_items:
                inp = torch.tensor([it["full_ids"]], dtype=torch.long, device="cuda:0")
                fkv_cpu = probe.capture_full_attn_kv(inp).to("cpu")
                pref = [it["prompt_len"] + int(c["thinking_token_pos"]) for c in it["ckpts"]]
                ys = [int(c["y_ckpt_corr"]) for c in it["ckpts"]]
                pos_cnt += sum(ys)
                neg_cnt += len(ys) - sum(ys)
                tr_cache.append((fkv_cpu, pref, ys))
                del inp
            cal_cache = []
            for it in cal_items:
                inp = torch.tensor([it["full_ids"]], dtype=torch.long, device="cuda:0")
                fkv_cpu = probe.capture_full_attn_kv(inp).to("cpu")
                pref = [it["prompt_len"] + int(c["thinking_token_pos"]) for c in it["ckpts"]]
                ys = [int(c["y_ckpt_corr"]) for c in it["ckpts"]]
                cal_cache.append((fkv_cpu, pref, ys))
                del inp
        torch.cuda.empty_cache()
        print(f"Cached train/cal KV in {time.perf_counter()-t_cache0:.1f}s (pos={pos_cnt}, neg={neg_cnt})", flush=True)

        pos_weight = torch.tensor([max(0.25, min(4.0, neg_cnt / max(pos_cnt, 1)))], dtype=torch.float32, device="cuda:0")
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        @torch.no_grad()
        def eval_cal() -> tuple[float, float]:
            probe.eval()
            all_lg, all_y = [], []
            losses = []
            for fkv_cpu, pref, ys in cal_cache:
                fkv = fkv_cpu.to("cuda:0")
                lg = probe.forward_from_kv(fkv, pref)
                yt = torch.tensor(ys, dtype=torch.float32, device="cuda:0")
                losses.append(float(criterion(lg, yt).item()))
                all_lg.extend(lg.cpu().tolist())
                all_y.extend(ys)
                del fkv
            auroc = float(roc_auc_score(all_y, all_lg)) if len(set(all_y)) > 1 else 0.5
            return float(np.mean(losses)), auroc

        zs_loss, zs_auroc = eval_cal()
        print(f"[Epoch 0 / Math Zero-Shot] cal_loss={zs_loss:.4f} cal_AUROC={zs_auroc:.4f}", flush=True)
        best_auroc = zs_auroc
        best_state = probe.state_dict_trainable()

        # Lightweight LoRA + head fine-tuning on mbpp_dev_train
        t_ft0 = time.perf_counter()
        optimizer = torch.optim.AdamW(probe.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for ep in range(1, args.epochs + 1):
            probe.train()
            order = list(range(len(tr_cache)))
            random.shuffle(order)
            optimizer.zero_grad()
            tr_losses = []
            for step_i, idx in enumerate(order, 1):
                fkv_cpu, pref, ys = tr_cache[idx]
                fkv = fkv_cpu.to("cuda:0")
                lg = probe.forward_from_kv(fkv, pref)
                yt = torch.tensor(ys, dtype=torch.float32, device="cuda:0")
                loss = criterion(lg, yt) / float(args.grad_accum)
                loss.backward()
                tr_losses.append(float(loss.item() * args.grad_accum))
                del fkv
                if step_i % args.grad_accum == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(probe.trainable_parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            c_loss, c_auroc = eval_cal()
            print(f"[Epoch {ep}/{args.epochs}] tr_loss={np.mean(tr_losses):.4f} cal_loss={c_loss:.4f} cal_AUROC={c_auroc:.4f}", flush=True)
            if c_auroc > best_auroc:
                best_auroc = c_auroc
                best_state = probe.state_dict_trainable()

        adapt_seconds = time.perf_counter() - t_ft0
        adapt_ckpt_path = run_dir / "code_adapted_seed42_probe.pt"
        torch.save(best_state, adapt_ckpt_path)
        del tr_cache, cal_cache
        torch.cuda.empty_cache()
        print(f"Saved code-adapted 1.99M probe (best cal_AUROC={best_auroc:.4f} vs ZS {zs_auroc:.4f}, {adapt_seconds:.1f}s) -> {adapt_ckpt_path}", flush=True)

    # Single-pass feature + hidden + BOTH (math_zs & code_adapt) KV logit extraction across all splits
    probe.eval()
    split_summaries = {}
    with torch.no_grad():
        for split in args.eval_splits:
            if not (rdir / f"{split}_causal_labels.jsonl").exists():
                continue
            items = prepare_items(rdir, split, tokenizer, args.max_seq_len)
            feat_path = run_dir / f"{split}_causal_features.jsonl"
            hidden_path = run_dir / f"{split}_deep_hidden.pt"
            hidden_chunks: list[torch.Tensor] = []
            hidden_meta: list[dict] = []
            t0 = time.perf_counter()
            n_rows = 0

            with feat_path.open("w", encoding="utf-8") as fh:
                for i, it in enumerate(items, 1):
                    ckpts = it["ckpts"]
                    prompt_len = it["prompt_len"]
                    valid_union_think = [int(c["thinking_token_pos"]) for c in ckpts]
                    valid_grid_think = [int(c["thinking_token_pos"]) for c in ckpts if c.get("is_grid_256")]
                    valid_union_abs = [prompt_len + p - 1 for p in valid_union_think]
                    valid_grid_abs = [prompt_len + p - 1 for p in valid_grid_think]
                    valid_union_pref = [prompt_len + p for p in valid_union_think]

                    layer_depth_drift: dict[int, list[float]] = {}
                    layer_step_drift: dict[int, list[float]] = {}
                    deep_hidden_buf: list[torch.Tensor] = []

                    def make_hook(l_idx: int):
                        def hook(_m, inputs, output):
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
                                    c_v = F.cosine_similarity(seg_means[k].unsqueeze(0), seg_means[k - 1].unsqueeze(0), dim=-1, eps=1e-9)
                                    s_drifts.append(float(1.0 - c_v.clamp(-1.0, 1.0).item()))
                                layer_step_drift[l_idx] = s_drifts
                            if l_idx == deepest_anchor:
                                u_idx = torch.tensor(valid_union_abs, dtype=torch.long, device=h_out.device)
                                deep_hidden_buf.append(h_out[0, u_idx, :].to(torch.float16).cpu())
                        return hook

                    hooks = [probe.layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in full_attn_layers]
                    inp = torch.tensor([it["full_ids"]], dtype=torch.long, device="cuda:0")
                    try:
                        fkv = probe.capture_full_attn_kv(inp)
                    finally:
                        for h in hooks:
                            h.remove()

                    kv_stats = {}
                    if valid_grid_abs:
                        for l_idx in full_attn_layers:
                            k_t, v_t = fkv.kv_by_layer[l_idx]
                            kv_stats[l_idx] = compute_plan_c_kv_signals_from_kv(k_t, v_t, valid_grid_abs)

                    # Score with frozen math zero-shot probe AND code-adapted probe
                    probe.load_state_dict_trainable(math_state)
                    lg_zs = probe.forward_from_kv(fkv, valid_union_pref).cpu().tolist()
                    probe.load_state_dict_trainable(best_state)
                    lg_ad = probe.forward_from_kv(fkv, valid_union_pref).cpu().tolist()
                    del fkv, inp
                    if i % 25 == 0:
                        torch.cuda.empty_cache()

                    grid_map = {p: g_i for g_i, p in enumerate(valid_grid_think)}
                    if deep_hidden_buf:
                        hidden_chunks.append(deep_hidden_buf[0])

                    for u_i, c in enumerate(ckpts):
                        tpos = int(c["thinking_token_pos"])
                        row = {
                            "sample_id": it["lb"]["sample_id"],
                            "root_id": it["lb"]["root_id"],
                            "trace_idx": int(it["lb"]["trace_idx"]),
                            "thinking_token_pos": tpos,
                            "is_grid_256": bool(c.get("is_grid_256")),
                            "is_native_refl": bool(c.get("is_native_refl")),
                            "hidden_row_idx": len(hidden_meta),
                            "logit_math_zs": round(float(lg_zs[u_i]), 6),
                            "logit_code_adapt": round(float(lg_ad[u_i]), 6),
                        }
                        if tpos in grid_map:
                            g_i = grid_map[tpos]
                            for l_idx in full_attn_layers:
                                st = kv_stats[l_idx][g_i]
                                row[f"L{l_idx}_k_norm_mean"] = round(st["k_norm_mean"], 6)
                                row[f"L{l_idx}_v_norm_mean"] = round(st["v_norm_mean"], 6)
                                row[f"L{l_idx}_k_norm_rel"] = round(st["k_norm_rel"], 6)
                                row[f"L{l_idx}_v_norm_rel"] = round(st["v_norm_rel"], 6)
                                row[f"L{l_idx}_cache_sim_max"] = round(st["cache_sim_max"], 6)
                                row[f"L{l_idx}_depth_drift"] = round(layer_depth_drift[l_idx][g_i], 6)
                                row[f"L{l_idx}_step_drift"] = round(layer_step_drift[l_idx][g_i], 6)
                        hidden_meta.append({"sample_id": it["lb"]["sample_id"], "thinking_token_pos": tpos})
                        fh.write(json.dumps(row) + "\n")
                        n_rows += 1

                    if i % 50 == 0 or i == len(items):
                        print(f"[Extract {split}] {i}/{len(items)} traces, {n_rows} rows ({time.perf_counter()-t0:.1f}s)", flush=True)

            h_mat = torch.cat(hidden_chunks, dim=0) if hidden_chunks else torch.empty((0, 0), dtype=torch.float16)
            torch.save({"hidden": h_mat, "meta": hidden_meta, "deepest_anchor": deepest_anchor}, hidden_path)
            split_summaries[split] = {"n_traces": len(items), "n_rows": n_rows, "elapsed_s": round(time.perf_counter() - t0, 1)}

    manifest = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
        "full_attn_layers": full_attn_layers,
        "zs_cal_auroc": round(zs_auroc, 4),
        "best_adapt_cal_auroc": round(best_auroc, 4),
        "adapt_seconds": round(adapt_seconds, 2),
        "splits": split_summaries,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL DONE -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
