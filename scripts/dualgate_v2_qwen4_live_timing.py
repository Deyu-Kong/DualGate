#!/usr/bin/env python3
"""
DualGate v2 Cross-Scale Experiment (Qwen4-35B-A3B):
Stage 3B: Real Same-Engine Interleaved Single-Stream Live Latency & Throughput Benchmark.

Measures real end-to-end wall-clock latency, TPOT, throughput (tok/s & req/min),
and verification overhead on the EXACT SAME `Qwen4CUDAGraphDecoder` (~50.8 tok/s):
  1. Full Reasoning (un-intervened Qwen4-35B-A3B, reasoning_effort=xhigh)
  2. DEER Serial (real 30-layer GDN conv+recurrent state snapshot/restore + real
     forced-answer trial decode + KV rollback on rejected checkpoints)
  3. DualGate (real Plan-C Channel-1 gate on 10 QSA anchor KV caches + real
     read-only 10-layer QSA Channel-2 Active KV Probe, zero GDN rollback)

Evaluates across MATH-500, AIME 24/25, and LiveCodeBench-v5.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import qwen4_turbo_engine as eng
from dualgate_v2_qwen4_rollouts_and_probe import (
    END_THINK_TAG,
    EOS_IDS,
    build_prompt_text,
    extract_boxed_prefix_and_len,
    grade_lcb,
    load_jsonl,
)
from dualgate_v2_qwen4_train_and_extract import FULL_ATTN_LAYERS, Qwen4HybridActiveKVProbe
from state_inference.thinking.causal_grid import compute_plan_c_kv_signals_from_kv
from state_inference.thinking.parsing import answers_equivalent, extract_math_answer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--feat-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-features-ch2")
    p.add_argument("--probe-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-causal-probe")
    p.add_argument("--output-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-live-timing")
    p.add_argument("--reasoning-effort", default="xhigh")
    p.add_argument("--n-math500", type=int, default=12)
    p.add_argument("--n-aime", type=int, default=10)
    p.add_argument("--n-lcb", type=int, default=10)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--w", type=int, default=2)
    p.add_argument("--deer-tau", type=float, default=0.95)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--max-think", type=int, default=3072)
    p.add_argument("--max-ans-math", type=int, default=384)
    p.add_argument("--max-ans-lcb", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def fit_g1_and_platt(feat_dir: Path, probe_dir: Path):
    """Fit Channel-1 logistic gate on train Plan-C KV features & Platt scaling on calibration."""
    def _load_grid(sp: str):
        f_rows = load_jsonl(feat_dir / f"{sp}_causal_features.jsonl")
        c_rows = load_jsonl(probe_dir / f"{sp}_causal_labels.jsonl")
        c_map = {}
        for r in c_rows:
            for c in r.get("checkpoints") or []:
                c_map[(r["sample_id"], r.get("trace_idx", 0), int(c["thinking_token_pos"]))] = c
        X_list, y_g1, y_ch2, logits_s42 = [], [], [], []
        feat_keys = [
            f"L{l}_{k}"
            for l in FULL_ATTN_LAYERS
            for k in ("k_norm_mean", "v_norm_mean", "k_norm_rel", "v_norm_rel", "cache_sim_max")
        ]
        for fr in f_rows:
            if not fr.get("is_grid_256"):
                continue
            key = (fr["sample_id"], fr.get("trace_idx", 0), int(fr["thinking_token_pos"]))
            cr = c_map.get(key)
            if cr is None or feat_keys[0] not in fr:
                continue
            X_list.append([float(fr[k]) for k in feat_keys])
            y_g1.append(int(cr.get("y_stable_256", cr["y_ckpt_corr"])))
            y_ch2.append(int(cr["y_ckpt_corr"]))
            logits_s42.append(float(fr["logit_s42"]))
        return np.asarray(X_list, dtype=np.float32), np.asarray(y_g1), np.asarray(y_ch2), np.asarray(logits_s42)

    X_tr, y_tr_g1, _, _ = _load_grid("train")
    _, _, y_cal_ch2, lg_cal = _load_grid("calibration")

    scaler = StandardScaler().fit(X_tr)
    g1_clf = LogisticRegression(C=0.5, max_iter=500).fit(scaler.transform(X_tr), y_tr_g1)

    platt_lr = LogisticRegression(C=10.0, solver="lbfgs").fit(lg_cal.reshape(-1, 1), y_cal_ch2)
    slope = max(1e-3, float(platt_lr.coef_[0, 0]))
    intercept = float(platt_lr.intercept_[0])
    return scaler, g1_clf, (slope, intercept)


@torch.no_grad()
def snapshot_decoder_state(dec: eng.Qwen4CUDAGraphDecoder) -> dict[str, Any]:
    """Snapshot all 30 GDN conv+recurrent states, PLE states, and static indices for DEER rollback."""
    gdn_conv = {k: v.clone() for k, v in dec.gdn_conv_states.items()}
    gdn_rec = {k: v.clone() for k, v in dec.gdn_rec_states.items()}
    ple_s1 = dec.ple_cache.get_conv_state(1, state_idx=1).clone()
    ple_s2 = dec.ple_cache.get_conv_state(1, state_idx=2).clone()
    return {
        "gdn_conv": gdn_conv,
        "gdn_rec": gdn_rec,
        "ple_s1": ple_s1,
        "ple_s2": ple_s2,
        "slot0": dec.cache_slot_0.clone(),
        "slot1": dec.cache_slot_1.clone(),
        "rope0": dec.rope_pos_0.clone(),
        "rope1": dec.rope_pos_1.clone(),
    }


@torch.no_grad()
def restore_decoder_state(dec: eng.Qwen4CUDAGraphDecoder, snap: dict[str, Any]) -> None:
    """Restore all 30 GDN states, PLE states, and static KV indices after rejected DEER trial."""
    for k, v in snap["gdn_conv"].items():
        dec.gdn_conv_states[k].copy_(v)
    for k, v in snap["gdn_rec"].items():
        dec.gdn_rec_states[k].copy_(v)
    dec.ple_cache.layers[1].conv_states[1].copy_(snap["ple_s1"])
    dec.ple_cache.layers[1].conv_states[2].copy_(snap["ple_s2"])
    dec.cache_slot_0.copy_(snap["slot0"])
    dec.cache_slot_1.copy_(snap["slot1"])
    dec.rope_pos_0.copy_(snap["rope0"])
    dec.rope_pos_1.copy_(snap["rope1"])


@torch.no_grad()
def run_single_item(
    dec: eng.Qwen4CUDAGraphDecoder,
    probe: Qwen4HybridActiveKVProbe,
    tok,
    rec: dict,
    task_type: str,
    mode: str,
    *,
    scaler,
    g1_clf,
    platt: tuple[float, float],
    args,
    item_seed: int,
) -> dict[str, Any]:
    prompt_txt = build_prompt_text(tok, rec, task_type, args.reasoning_effort)
    p_ids = tok.encode(prompt_txt, add_special_tokens=False)
    inp_ids = torch.tensor([p_ids], dtype=torch.long, device="cuda:0")
    attn_mask = torch.ones_like(inp_ids)
    end_think_id = tok.encode(END_THINK_TAG, add_special_tokens=False)[0]
    suffix_ids = tok.encode(
        f"\n{END_THINK_TAG}\n```python\n" if task_type == "livecodebench" else f"\n{END_THINK_TAG}\nTherefore, the final answer is \\boxed{{",
        add_special_tokens=False,
    )
    max_ans = args.max_ans_lcb if task_type == "livecodebench" else args.max_ans_math
    trial_max = 50 if task_type == "livecodebench" else 24

    gen_rng = torch.Generator(device="cuda:1")
    gen_rng.manual_seed(item_seed)

    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    t_total0 = time.perf_counter()

    # Prefill
    logits = dec.prefill(inp_ids, attn_mask)
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    prefill_ms = (time.perf_counter() - t_total0) * 1000.0

    next_tok = eng.sample_next_token(logits[:, -1, :], do_sample=True, temperature=1.0, top_p=0.95, top_k=20, generator=gen_rng)
    tok_id = int(next_tok.item())
    next_tok_0 = next_tok.to("cuda:0")

    think_ids: list[int] = []
    ans_ids: list[int] = []
    in_think = True
    early_stopped = False
    verify_calls = 0
    rej_trial_tokens = 0
    gdn_snap_restore_ms = 0.0
    trial_dec_ms = 0.0
    ch1_ch2_ms = 0.0
    consec_high_g1 = 0
    prompt_len = len(p_ids)
    max_think_allowed = min(args.max_think, args.max_len - prompt_len - max_ans - 32)

    while True:
        if tok_id in EOS_IDS:
            break
        if in_think:
            if tok_id == end_think_id:
                in_think = False
            else:
                think_ids.append(tok_id)
                th_len = len(think_ids)

                # Check early-stop at stride=256 grid
                if mode in ("dualgate", "deer_serial") and th_len >= args.stride and (th_len % args.stride == 0):
                    cur_slot = int(dec.cache_slot_0.item())
                    if mode == "dualgate":
                        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                        t_v0 = time.perf_counter()
                        # Channel-1 Plan-C features directly from live 10-layer static KV caches
                        feats = []
                        for l_idx in FULL_ATTN_LAYERS:
                            k_live = dec.k_caches[l_idx][:, :, :cur_slot, :]
                            v_live = dec.v_caches[l_idx][:, :, :cur_slot, :]
                            st = compute_plan_c_kv_signals_from_kv(k_live, v_live, [cur_slot - 1])[0]
                            feats.extend([st["k_norm_mean"], st["v_norm_mean"], st["k_norm_rel"], st["v_norm_rel"], st["cache_sim_max"]])
                        p_g1 = float(g1_clf.predict_proba(scaler.transform(np.asarray([feats], dtype=np.float32)))[0, 1])
                        if p_g1 >= args.tau1:
                            consec_high_g1 += 1
                        else:
                            consec_high_g1 = 0

                        if consec_high_g1 >= args.w:
                            verify_calls += 1
                            live_kv = {
                                l_idx: (dec.k_caches[l_idx][:, :, :cur_slot, :], dec.v_caches[l_idx][:, :, :cur_slot, :])
                                for l_idx in FULL_ATTN_LAYERS
                            }
                            lg_ch2 = float(probe.forward_from_kv(live_kv, cur_slot, [cur_slot]).item())
                            p_ch2 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, platt[0] * lg_ch2 + platt[1]))))
                            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                            ch1_ch2_ms += (time.perf_counter() - t_v0) * 1000.0
                            if p_ch2 >= args.tau2:
                                early_stopped = True
                                in_think = False
                                # Feed forced closing tag + suffix into decoder seamlessly
                                for sid in suffix_ids:
                                    s_t = torch.tensor([[sid]], dtype=torch.long, device="cuda:0")
                                    logits = dec.decode_step(s_t)
                                next_tok = eng.sample_next_token(logits[:, -1, :], do_sample=False)
                                tok_id = int(next_tok.item())
                                next_tok_0 = next_tok.to("cuda:0")
                                continue
                        else:
                            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                            ch1_ch2_ms += (time.perf_counter() - t_v0) * 1000.0

                    elif mode == "deer_serial":
                        verify_calls += 1
                        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                        t_s0 = time.perf_counter()
                        snap = snapshot_decoder_state(dec)
                        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                        gdn_snap_restore_ms += (time.perf_counter() - t_s0) * 1000.0

                        t_tr0 = time.perf_counter()
                        tr_logits = logits
                        for sid in suffix_ids:
                            s_t = torch.tensor([[sid]], dtype=torch.long, device="cuda:0")
                            tr_logits = dec.decode_step(s_t)
                        tr_ids = []
                        tr_probs = []
                        for _ in range(trial_max):
                            nt_tr, np_tr = eng.sample_next_token(tr_logits[:, -1, :], do_sample=False, return_prob=True)
                            tid_tr = int(nt_tr.item())
                            if tid_tr in EOS_IDS:
                                break
                            tr_ids.append(tid_tr)
                            tr_probs.append(float(np_tr.item()))
                            if task_type == "math" and "}" in tok.decode([tid_tr]):
                                break
                            tr_logits = dec.decode_step(nt_tr.to("cuda:0"))
                        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                        trial_dec_ms += (time.perf_counter() - t_tr0) * 1000.0

                        geom_conf = math.exp(sum(math.log(max(p, 1e-12)) for p in tr_probs) / max(len(tr_probs), 1)) if tr_probs else 0.0
                        if geom_conf >= args.deer_tau:
                            early_stopped = True
                            in_think = False
                            ans_ids.extend(tr_ids)
                            break
                        else:
                            rej_trial_tokens += len(tr_ids) + len(suffix_ids)
                            t_r0 = time.perf_counter()
                            restore_decoder_state(dec, snap)
                            torch.cuda.synchronize(0); torch.cuda.synchronize(1)
                            gdn_snap_restore_ms += (time.perf_counter() - t_r0) * 1000.0

                if th_len >= max_think_allowed:
                    in_think = False
                    for sid in suffix_ids:
                        s_t = torch.tensor([[sid]], dtype=torch.long, device="cuda:0")
                        logits = dec.decode_step(s_t)
                    next_tok = eng.sample_next_token(logits[:, -1, :], do_sample=False)
                    tok_id = int(next_tok.item())
                    next_tok_0 = next_tok.to("cuda:0")
                    continue
        else:
            ans_ids.append(tok_id)
            if len(ans_ids) >= max_ans:
                break

        logits = dec.decode_step(next_tok_0)
        next_tok = eng.sample_next_token(logits[:, -1, :], do_sample=True, temperature=1.0, top_p=0.95, top_k=20, generator=gen_rng)
        tok_id = int(next_tok.item())
        next_tok_0 = next_tok.to("cuda:0")

    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    wall_s = time.perf_counter() - t_total0

    ans_txt = tok.decode(ans_ids, skip_special_tokens=True)
    if task_type == "math":
        if early_stopped:
            pred, _ = extract_boxed_prefix_and_len(ans_txt)
        else:
            pred = extract_math_answer(ans_txt)
        corr = int(pred is not None and answers_equivalent(pred, str(rec.get("reference_answer", ""))))
    else:
        corr, _ = grade_lcb(rec, ans_txt, started_with_fence=early_stopped)

    useful_toks = len(think_ids) + len(ans_ids)
    total_gen_toks = useful_toks + rej_trial_tokens
    return {
        "sample_id": rec.get("sample_id"),
        "correct": corr,
        "early_stopped": early_stopped,
        "think_tokens": len(think_ids),
        "ans_tokens": len(ans_ids),
        "useful_tokens": useful_toks,
        "rej_trial_tokens": rej_trial_tokens,
        "total_gen_tokens": total_gen_toks,
        "verify_calls": verify_calls,
        "wall_s": round(wall_s, 3),
        "prefill_ms": round(prefill_ms, 2),
        "gdn_snap_restore_ms": round(gdn_snap_restore_ms, 2),
        "trial_dec_ms": round(trial_dec_ms, 2),
        "ch1_ch2_ms": round(ch1_ch2_ms, 2),
    }


def summarize_mode(rows: list[dict], ref_wall: float, ref_toks: float) -> dict[str, Any]:
    n = max(len(rows), 1)
    tot_wall = sum(r["wall_s"] for r in rows)
    mean_wall = tot_wall / n
    walls = sorted(r["wall_s"] for r in rows)
    tot_useful = sum(r["useful_tokens"] for r in rows)
    tot_gen = sum(r["total_gen_tokens"] for r in rows)
    mean_useful = tot_useful / n
    return {
        "n": len(rows),
        "acc_pct": round(100.0 * sum(r["correct"] for r in rows) / n, 2),
        "mean_think_tokens": round(sum(r["think_tokens"] for r in rows) / n, 1),
        "mean_total_tokens": round(mean_useful, 1),
        "token_save_vs_full_pct": round(100.0 * (1.0 - mean_useful / max(ref_toks, 1e-6)), 2),
        "mean_rej_trial_tokens": round(sum(r["rej_trial_tokens"] for r in rows) / n, 1),
        "mean_verify_calls": round(sum(r["verify_calls"] for r in rows) / n, 2),
        "total_wall_s": round(tot_wall, 2),
        "mean_total_s": round(mean_wall, 2),
        "p50_total_s": round(float(np.median(walls)), 2),
        "speedup_vs_full": round(ref_wall / max(tot_wall, 1e-6), 3),
        "gen_throughput_tok_per_s": round(tot_gen / max(tot_wall, 1e-6), 2),
        "useful_throughput_tok_per_s": round(tot_useful / max(tot_wall, 1e-6), 2),
        "decode_tpot_ms": round((tot_wall * 1000.0) / max(tot_gen, 1), 2),
        "req_throughput_per_min": round(60.0 * n / max(tot_wall, 1e-6), 2),
        "mean_gdn_snap_restore_ms": round(sum(r["gdn_snap_restore_ms"] for r in rows) / n, 2),
        "mean_trial_dec_ms": round(sum(r["trial_dec_ms"] for r in rows) / n, 2),
        "mean_ch1_ch2_ms": round(sum(r["ch1_ch2_ms"] for r in rows) / n, 2),
    }


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat()
    feat_dir = REPO_ROOT / args.feat_dir
    probe_dir = REPO_ROOT / args.probe_dir
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler, g1_clf, platt = fit_g1_and_platt(feat_dir, probe_dir)
    model, tok = eng.load_qwen4_dual_gpu(args.model)
    probe = Qwen4HybridActiveKVProbe(model, rank=8, alpha=16.0)
    probe.load_state_dict_trainable(torch.load(feat_dir / "seed_42_probe.pt", map_location="cpu"))
    probe.head.eval()
    dec = eng.Qwen4CUDAGraphDecoder(model, batch_size=1, max_len=args.max_len)

    # Interleaved live benchmark across MATH-500, AIME, and LiveCodeBench-v5
    specs = [
        ("math500", "math", REPO_ROOT / "data/ch3/test_math500.jsonl", args.n_math500),
        ("aime", "math", REPO_ROOT / "data/ch3/test_aime.jsonl", args.n_aime),
        ("livecodebench_v5", "livecodebench", REPO_ROOT / "data/dualgate_v2/livecodebench_v5_120.jsonl", args.n_lcb),
    ]
    summary: dict[str, Any] = {}
    for name, task_type, path, lim in specs:
        # Select items that actually have >= 256 thinking tokens in full rollouts (or first lim items cleanly)
        recs = load_jsonl(path)[:lim]
        per_mode: dict[str, list[dict]] = {"full": [], "deer_serial": [], "dualgate": []}
        print(f"\n=== [Qwen4 Live Timing] {name} (n={len(recs)}, interleaved Full / DEER / DualGate) ===", flush=True)
        for i, rec in enumerate(recs):
            for mode in ("full", "deer_serial", "dualgate"):
                r = run_single_item(
                    dec, probe, tok, rec, task_type, mode,
                    scaler=scaler, g1_clf=g1_clf, platt=platt,
                    args=args, item_seed=args.seed + i,
                )
                per_mode[mode].append(r)
            print(
                f"  [{name} {i+1}/{len(recs)}] Full={per_mode['full'][-1]['wall_s']:.2f}s({per_mode['full'][-1]['useful_tokens']}t) "
                f"| DEER={per_mode['deer_serial'][-1]['wall_s']:.2f}s({per_mode['deer_serial'][-1]['useful_tokens']}t) "
                f"| DG={per_mode['dualgate'][-1]['wall_s']:.2f}s({per_mode['dualgate'][-1]['useful_tokens']}t)",
                flush=True,
            )

        ref_wall = sum(r["wall_s"] for r in per_mode["full"])
        ref_toks = sum(r["useful_tokens"] for r in per_mode["full"]) / max(len(recs), 1)
        s_full = summarize_mode(per_mode["full"], ref_wall, ref_toks)
        s_deer = summarize_mode(per_mode["deer_serial"], ref_wall, ref_toks)
        s_dg = summarize_mode(per_mode["dualgate"], ref_wall, ref_toks)
        summary[name] = {
            "full": s_full,
            "deer_serial": s_deer,
            "dualgate": s_dg,
            "speedup_dualgate_over_deer": round(s_deer["total_wall_s"] / max(s_dg["total_wall_s"], 1e-6), 3),
        }
        print(f"  => [{name}] Full: {s_full['acc_pct']}% {s_full['mean_total_s']}s ({s_full['useful_throughput_tok_per_s']} tok/s) "
              f"| DEER: {s_deer['acc_pct']}% {s_deer['mean_total_s']}s (trial={s_deer['mean_trial_dec_ms']}ms) "
              f"| DualGate: {s_dg['acc_pct']}% {s_dg['mean_total_s']}s ({s_dg['speedup_vs_full']}x vs Full, {summary[name]['speedup_dualgate_over_deer']}x vs DEER, ch1+ch2={s_dg['mean_ch1_ch2_ms']}ms)",
              flush=True)

    out_obj = {
        "experiment_id": "qwen4-35b-a3b-live-timing-001",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "summary": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[Qwen4-Live] COMPLETE! Saved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
