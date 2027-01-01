#!/usr/bin/env python3
"""DualGate v4 Comprehensive Rigor Audit (CPU-only offline replay on frozen strict 256-grid).

Addresses IJCAI-27 Review P0-1, P0-2, P0-4, P1-2, and P1-3:
  1. P0-1 (Strong Theory): Trajectory-Max Conformal Calibration (exact trajectory-level
     guarantee for ANY fixed prefix-causal scheduler, root-level exchangeable) vs.
     Pooled Sequential Alpha-Spending + full 2x3 Attribution Matrix (FS%, Cond-FS%,
     C->W, W->C, calibration resolution n0 / N_roots / k*).
  2. P0-2 (Equal-Call & Equal-Risk Same-Verifier Comparison): Frozen seed-42 Gate-2
     under DualGate, Periodic, Delayed-Start Periodic, Random (20-seed avg), Natural
     Reflection Cue, and Length-Only schedulers, matched on calibration Calls and FS%
     (plus per-dataset matched oracle frontier), with direct paired problem-root 95% CIs.
  3. P0-4 (U-ADA Audit): Exact accounting of warmup requests (in denominator), t=256
     anchor calls, normal Gate-2 calls, deduplicated total calls; 20-seed random order
     permutations for Continuous U-ADA, Frozen-20 U-ADA (amortized 0 extra calls after
     warmup), t=512 anchor, Mixed 4-domain OOD stream, and Fixed source calibration.
  4. P1-2 (Length-Only & Truncation Bias): Position-stratified AUROC (5 buckets),
     Gate-1-selected subset Gate-2 precision/AUROC/Brier/ECE, Natural-Closed vs.
     Budget-Truncated trace breakdown, and exact y_stable_256 / invalid-answer audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kt1-probe-dir", default="results/runs/dualgate-v2/kt1-causal-probe-vllm-001")
    p.add_argument("--kt1-feat-dir", default="results/runs/dualgate-v2/kt1-features-ch2-001")
    p.add_argument("--md-probe-dir", default="results/runs/dualgate-v2/v2-multidomain-vllm-001")
    p.add_argument("--md-feat-dir", default="results/runs/dualgate-v2/v2-code-adapt-001")
    p.add_argument("--output-json", default="reports/dualgate-v2/v4_rigor_audit_summary.json")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_positive_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if slope <= 0.0:
        return 1.0, 0.0
    return slope, intercept


def apply_platt(logits: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    return sigmoid(platt[0] * logits + platt[1])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 4)


def load_split_merged(
    probe_dir: Path, feat_dir: Path, split: str, load_hidden: bool = False
) -> tuple[list[dict], np.ndarray | None]:
    label_rows = load_jsonl(probe_dir / f"{split}_causal_labels.jsonl")
    feat_rows = load_jsonl(feat_dir / f"{split}_causal_features.jsonl")
    h_mat = None
    if load_hidden:
        h_obj = torch.load(feat_dir / f"{split}_deep_hidden.pt", map_location="cpu", weights_only=False)
        h_mat = h_obj["hidden"].float().numpy()

    feat_map: dict[tuple[str, int, int], dict] = {}
    for fr in feat_rows:
        feat_map[(fr["sample_id"], int(fr["trace_idx"]), int(fr["thinking_token_pos"]))] = fr

    traces: list[dict] = []
    for lr in label_rows:
        sid = lr["sample_id"]
        tidx = int(lr["trace_idx"])
        merged_ckpts = []
        for c in lr["checkpoints"]:
            key = (sid, tidx, int(c["thinking_token_pos"]))
            fr = feat_map.get(key)
            if fr is None:
                continue
            merged_ckpts.append({**c, **fr})

        if lr["has_end_tag"]:
            ref_corr = int(bool(lr["final_answer_correct"]))
            ref_think = int(lr["thinking_tokens"])
            ref_ans = int(lr.get("answer_tokens", 0))
            ref_total = ref_think + ref_ans
        elif lr.get("cap_forced"):
            cf = lr["cap_forced"]
            ref_corr = int(cf["y_ckpt_corr"])
            ref_think = int(cf["thinking_token_pos"])
            ref_total = ref_think + int(cf["trial_tokens_with_fmt"])
        elif merged_ckpts:
            last = merged_ckpts[-1]
            ref_corr = int(last["y_ckpt_corr"])
            ref_think = int(last["thinking_token_pos"])
            ref_total = ref_think + int(last["trial_tokens_with_fmt"])
        else:
            ref_corr = 0
            ref_think = int(lr["thinking_tokens"])
            ref_total = ref_think + 8

        traces.append(
            {
                "sample_id": sid,
                "root_id": lr["root_id"],
                "trace_idx": tidx,
                "level": lr.get("level"),
                "has_end_tag": bool(lr["has_end_tag"]),
                "thinking_tokens": int(lr["thinking_tokens"]),
                "ref_corr": ref_corr,
                "ref_think": ref_think,
                "ref_total": ref_total,
                "ckpts": merged_ckpts,
            }
        )
    return traces, h_mat


def paired_root_bootstrap_diff(
    roots: list[str],
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    scale: float = 100.0,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, list[float]]:
    """Bootstrap 95% CI for mean(a_vals - b_vals) * scale, clustered by root_id."""
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots):
        by_root[rt].append(i)
    unique_roots = sorted(by_root.keys())
    n_r = len(unique_roots)
    r_cnt = np.array([len(by_root[rt]) for rt in unique_roots], dtype=np.float64)
    r_diff = np.array([float(np.sum(a_vals[by_root[rt]] - b_vals[by_root[rt]])) for rt in unique_roots], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_r, size=(n_boot, n_r))
    deltas = (r_diff[idx].sum(axis=1) / r_cnt[idx].sum(axis=1)) * scale
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    point = float((a_vals.mean() - b_vals.mean()) * scale)
    return round(point, 2), [round(float(lo), 2), round(float(hi), 2)]


def paired_root_bootstrap_save_diff(
    roots: list[str],
    ref_toks: np.ndarray,
    a_toks: np.ndarray,
    b_toks: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, list[float]]:
    """Bootstrap 95% CI for Save%(a) - Save%(b) = (sum(b_toks) - sum(a_toks)) / sum(ref_toks) * 100."""
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots):
        by_root[rt].append(i)
    unique_roots = sorted(by_root.keys())
    n_r = len(unique_roots)
    r_ref = np.array([float(np.sum(ref_toks[by_root[rt]])) for rt in unique_roots], dtype=np.float64)
    r_diff = np.array([float(np.sum(b_toks[by_root[rt]] - a_toks[by_root[rt]])) for rt in unique_roots], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_r, size=(n_boot, n_r))
    deltas = (r_diff[idx].sum(axis=1) / np.maximum(r_ref[idx].sum(axis=1), 1.0)) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    point = float((b_toks.sum() - a_toks.sum()) / max(ref_toks.sum(), 1.0) * 100.0)
    return round(point, 2), [round(float(lo), 2), round(float(hi), 2)]


def summarize_outcomes(
    traces: list[dict],
    outcomes: list[dict],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    roots = [t["root_id"] for t in traces]
    ref_corr = np.array([t["ref_corr"] for t in traces], dtype=np.float64)
    pol_corr = np.array([o["corr"] for o in outcomes], dtype=np.float64)
    ref_tok = np.array([t["ref_total"] for t in traces], dtype=np.float64)
    pol_tok = np.array([o["total_tokens"] for o in outcomes], dtype=np.float64)
    calls = np.array([o["calls"] for o in outcomes], dtype=np.float64)
    stopped = np.array([o["early_stopped"] for o in outcomes], dtype=np.int64)
    false_stop = np.array([1 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0 for o in outcomes], dtype=np.float64)

    d_acc, ci_acc = paired_root_bootstrap_diff(roots, pol_corr, ref_corr, 100.0, n_boot, seed)
    save_pct = float((1.0 - pol_tok.sum() / max(ref_tok.sum(), 1.0)) * 100.0)
    c_to_w = int(np.sum((ref_corr == 1) & (pol_corr == 0)))
    w_to_c = int(np.sum((ref_corr == 0) & (pol_corr == 1)))
    n_tot = len(traces)
    n_stop = int(stopped.sum())
    cond_fs = (float(false_stop.sum()) / n_stop * 100.0) if n_stop > 0 else 0.0

    # Also root-level FS% (fraction of roots with >=1 false stop; same as trace-level when 1 rollout/root)
    by_root_fs: dict[str, list[float]] = defaultdict(list)
    for rt, fs in zip(roots, false_stop):
        by_root_fs[rt].append(float(fs))
    root_mean_fs = float(np.mean([np.mean(v) for v in by_root_fs.values()]) * 100.0)

    return {
        "n_traces": n_tot,
        "n_roots": len(by_root_fs),
        "acc_pct": round(float(pol_corr.mean() * 100.0), 2),
        "delta_pp": d_acc,
        "ci95_pp": ci_acc,
        "save_pct": round(save_pct, 2),
        "mean_total_tokens": round(float(pol_tok.mean()), 1),
        "mean_calls": round(float(calls.mean()), 2),
        "stop_rate_pct": round(n_stop / max(n_tot, 1) * 100.0, 2),
        "fs_pct": round(float(false_stop.mean() * 100.0), 2),
        "root_fs_pct": round(root_mean_fs, 2),
        "cond_fs_pct": round(cond_fs, 2),
        "c_to_w": c_to_w,
        "w_to_c": w_to_c,
        "c_to_w_pct": round(c_to_w / max(n_tot, 1) * 100.0, 2),
        "w_to_c_pct": round(w_to_c / max(n_tot, 1) * 100.0, 2),
    }


def paired_compare_vs_dg(
    traces: list[dict],
    other_out: list[dict],
    dg_out: list[dict],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired (other - DualGate) 95% CIs on Acc, Save, Calls, FS%."""
    roots = [t["root_id"] for t in traces]
    ref_tok = np.array([t["ref_total"] for t in traces], dtype=np.float64)
    o_corr = np.array([o["corr"] for o in other_out], dtype=np.float64)
    d_corr = np.array([o["corr"] for o in dg_out], dtype=np.float64)
    o_tok = np.array([o["total_tokens"] for o in other_out], dtype=np.float64)
    d_tok = np.array([o["total_tokens"] for o in dg_out], dtype=np.float64)
    o_calls = np.array([o["calls"] for o in other_out], dtype=np.float64)
    d_calls = np.array([o["calls"] for o in dg_out], dtype=np.float64)
    o_fs = np.array([1.0 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0.0 for o in other_out])
    d_fs = np.array([1.0 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0.0 for o in dg_out])

    da, cia = paired_root_bootstrap_diff(roots, o_corr, d_corr, 100.0, n_boot, seed)
    ds, cis = paired_root_bootstrap_save_diff(roots, ref_tok, o_tok, d_tok, n_boot, seed)
    dc, cic = paired_root_bootstrap_diff(roots, o_calls, d_calls, 1.0, n_boot, seed)
    df, cif = paired_root_bootstrap_diff(roots, o_fs, d_fs, 100.0, n_boot, seed)
    return {
        "diff_acc_pp": da,
        "diff_acc_ci95": cia,
        "diff_save_pp": ds,
        "diff_save_ci95": cis,
        "diff_calls": dc,
        "diff_calls_ci95": cic,
        "diff_fs_pp": df,
        "diff_fs_ci95": cif,
    }


def get_candidate_checkpoints(
    trace: dict,
    scheduler: str,
    *,
    tau1: float = 0.70,
    w: int = 2,
    l_min: int = 256,
    period: int = 256,
    l_start: int = 256,
    rand_prob: float = 1.0,
    refl_step: int = 1,
    len_tau: float = 0.50,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Return the exact sequence of checkpoints that `scheduler` would query assuming every check rejects.

    Because Gate 1 resets n_hit=0 on rejection, this matches exact online replay up to the first exit!
    """
    if scheduler == "native_refl":
        refl_ckpts = [c for c in trace["ckpts"] if c.get("is_native_refl")]
        return [c for i, c in enumerate(refl_ckpts) if (i % refl_step == 0)]

    grid = [c for c in trace["ckpts"] if c.get("is_grid_256")]
    queried: list[dict] = []

    if scheduler == "otv_every":
        return [c for c in grid if int(c["thinking_token_pos"]) >= l_min]
    elif scheduler == "periodic":
        return [c for c in grid if int(c["thinking_token_pos"]) >= l_min and int(c["thinking_token_pos"]) % period == 0]
    elif scheduler == "delayed_periodic":
        return [
            c
            for c in grid
            if int(c["thinking_token_pos"]) >= l_start
            and (int(c["thinking_token_pos"]) - l_start) % period == 0
        ]
    elif scheduler == "random":
        assert rng is not None
        for c in grid:
            if int(c["thinking_token_pos"]) >= l_min and rng.random() < rand_prob:
                queried.append(c)
        return queried
    elif scheduler == "dualgate":
        n_hit = 0
        for c in grid:
            pos = int(c["thinking_token_pos"])
            n_hit = (n_hit + 1) if (c["p_ch1"] >= tau1) else 0
            if pos >= l_min and n_hit >= w:
                queried.append(c)
                n_hit = 0  # rejection resets n_hit
        return queried
    elif scheduler == "length_only":
        n_hit = 0
        for c in grid:
            pos = int(c["thinking_token_pos"])
            n_hit = (n_hit + 1) if (c["p_len"] >= len_tau) else 0
            if pos >= l_min and n_hit >= w:
                queried.append(c)
                n_hit = 0
        return queried
    else:
        raise ValueError(f"Unknown scheduler: {scheduler}")


def eval_with_decision_rule(
    traces: list[dict],
    scheduler: str,
    decision_mode: str,  # "fixed" | "pooled_alpha" | "tm_conformal" | "tm_conformal_weighted"
    *,
    sched_kwargs: dict[str, Any] | None = None,
    p_key: str = "p_ch2_s42",
    logit_key: str = "logit_s42",
    tau2: float = 0.85,
    u0_sorted: np.ndarray | None = None,
    alpha: float = 0.15,
    rho: float = 0.5,
    tm_quantile: float | None = None,
    k_offsets: np.ndarray | None = None,
    rand_seed: int = 42,
) -> list[dict]:
    sched_kwargs = dict(sched_kwargs or {})
    rng = np.random.default_rng(rand_seed) if scheduler == "random" else None
    n0 = len(u0_sorted) if u0_sorted is not None else 0
    outcomes: list[dict] = []

    for t in traces:
        cand = get_candidate_checkpoints(t, scheduler, rng=rng, **sched_kwargs)
        calls = 0
        stopped_ckpt = None
        for k_idx, c in enumerate(cand, start=1):
            calls += 1
            u = float(c[logit_key])
            passed = False
            if decision_mode == "fixed":
                passed = float(c[p_key]) >= tau2
            elif decision_mode == "pooled_alpha":
                assert u0_sorted is not None
                # conformal p-value: (1 + #{u_i >= u}) / (n0 + 1)
                idx_ge = int(np.searchsorted(u0_sorted, u, side="left"))
                cnt_ge = n0 - idx_ge
                p_val = (1.0 + cnt_ge) / (n0 + 1.0)
                alpha_k = alpha * (1.0 - rho) * (rho ** (k_idx - 1))
                passed = p_val <= alpha_k
            elif decision_mode == "tm_conformal":
                assert tm_quantile is not None
                passed = u > tm_quantile  # strictly greater guarantees containment!
            elif decision_mode == "tm_conformal_weighted":
                assert tm_quantile is not None and k_offsets is not None
                off = float(k_offsets[min(k_idx - 1, len(k_offsets) - 1)])
                passed = (u - off) > tm_quantile
            else:
                raise ValueError(decision_mode)

            if passed:
                stopped_ckpt = c
                break

        if stopped_ckpt is not None:
            outcomes.append(
                {
                    "corr": int(stopped_ckpt["y_ckpt_corr"]),
                    "total_tokens": int(stopped_ckpt["thinking_token_pos"]) + int(stopped_ckpt["trial_tokens_with_fmt"]),
                    "calls": calls,
                    "early_stopped": 1,
                    "stop_pos": int(stopped_ckpt["thinking_token_pos"]),
                }
            )
        else:
            outcomes.append(
                {
                    "corr": t["ref_corr"],
                    "total_tokens": t["ref_total"],
                    "calls": calls,
                    "early_stopped": 0,
                    "stop_pos": -1,
                }
            )
    return outcomes


def calibrate_trajectory_max(
    cal_traces: list[dict],
    scheduler: str,
    *,
    sched_kwargs: dict[str, Any] | None = None,
    logit_key: str = "logit_s42",
    alpha: float = 0.10,
    root_mode: str = "single_rollout",  # "single_rollout" (trace_idx==0) | "root_max" (max across rollouts of root)
    k_offsets: np.ndarray | None = None,
    rand_seed: int = 42,
) -> dict[str, Any]:
    """Compute exact problem-level Trajectory-Max Conformal quantile on calibration roots."""
    sched_kwargs = dict(sched_kwargs or {})
    rng = np.random.default_rng(rand_seed) if scheduler == "random" else None
    by_root: dict[str, list[dict]] = defaultdict(list)
    for t in cal_traces:
        by_root[t["root_id"]].append(t)

    root_max_scores: list[float] = []
    n_wrong_active_roots = 0
    for rt in sorted(by_root.keys()):
        r_traces = sorted(by_root[rt], key=lambda x: x["trace_idx"])
        use_traces = r_traces[:1] if root_mode == "single_rollout" else r_traces
        m_val = -float("inf")
        for t in use_traces:
            cand = get_candidate_checkpoints(t, scheduler, rng=rng, **sched_kwargs)
            for k_idx, c in enumerate(cand, start=1):
                if int(c["y_ckpt_corr"]) == 0:
                    sc = float(c[logit_key])
                    if k_offsets is not None:
                        sc -= float(k_offsets[min(k_idx - 1, len(k_offsets) - 1)])
                    if sc > m_val:
                        m_val = sc
        if math.isfinite(m_val):
            n_wrong_active_roots += 1
        root_max_scores.append(m_val)

    arr = np.sort(np.array(root_max_scores, dtype=np.float64))
    n_cal = len(arr)
    # Conservative split-conformal order statistic: ceil((N+1)*(1-alpha))-th smallest (1-indexed)
    rank_1idx = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if rank_1idx > n_cal:
        q = float("inf")
    else:
        q = float(arr[max(0, rank_1idx - 1)])
    return {
        "n_cal_roots": n_cal,
        "n_wrong_active_roots": n_wrong_active_roots,
        "alpha": alpha,
        "rank_1idx": rank_1idx,
        "quantile": q,
        "min_achievable_alpha": round(1.0 / (n_cal + 1.0), 4),
    }


def make_len_features(pos: int) -> list[float]:
    p = float(pos)
    return [p / 8192.0, math.log(max(p, 1.0)), (p / 8192.0) ** 2, 1.0 if p >= 1024 else 0.0, 1.0 if p >= 2048 else 0.0]


def run_uada_stream(
    traces: list[dict],
    *,
    src_mu: float,
    src_sd: float,
    platt_g2: tuple[float, float],
    tau1: float = 0.70,
    tau2: float = 0.85,
    w: int = 2,
    anchor_pos: int = 256,
    warmup_n: int = 20,
    freeze_after_warmup: bool = False,
    std_floor: float = 1e-3,
    tm_quantile: float | None = None,
    use_tm: bool = False,
) -> dict[str, Any]:
    """Simulate strictly causal Online U-ADA with exact accounting of anchor vs normal calls."""
    anchor_logits: list[float] = []
    outcomes: list[dict] = []

    n_short = 0
    n_warmup = 0
    n_anchor_calls = 0
    n_g1_g2_calls = 0
    n_dedup_total_calls = 0

    for req_idx, t in enumerate(traces):
        grid = [c for c in t["ckpts"] if c.get("is_grid_256")]
        pos_map = {int(c["thinking_token_pos"]): c for c in grid}

        if not grid or int(grid[-1]["thinking_token_pos"]) < anchor_pos:
            n_short += 1

        # Strictly causal: statistics for request `req_idx` use ONLY prior requests' anchors!
        ready = len(anchor_logits) >= warmup_n
        if not ready:
            n_warmup += 1

        cur_mu = float(np.mean(anchor_logits)) if ready else src_mu
        cur_sd = max(float(np.std(anchor_logits, ddof=1)) if len(anchor_logits) >= 2 else src_sd, std_floor)

        queried_positions: set[int] = set()
        # Step A: Decide whether we collect an anchor call at `anchor_pos`
        need_anchor_collect = (not freeze_after_warmup) or (len(anchor_logits) < warmup_n)
        collected_anchor_logit = None
        if need_anchor_collect and (anchor_pos in pos_map):
            collected_anchor_logit = float(pos_map[anchor_pos]["logit_math_zs"])
            n_anchor_calls += 1
            queried_positions.add(anchor_pos)

        # Step B: Normal Gate-1 -> Gate-2 execution (fail-closed during warm-up!)
        stopped_ckpt = None
        req_g1_calls = 0
        if ready:
            n_hit = 0
            for c in grid:
                pos = int(c["thinking_token_pos"])
                n_hit = (n_hit + 1) if (c["p_ch1"] >= tau1) else 0
                if pos >= 256 and n_hit >= w:
                    req_g1_calls += 1
                    queried_positions.add(pos)
                    u_raw = float(c["logit_math_zs"])
                    u_aligned = (u_raw - cur_mu) / cur_sd * src_sd + src_mu
                    if use_tm:
                        assert tm_quantile is not None
                        passed = u_aligned > tm_quantile
                    else:
                        p_cal = float(apply_platt(np.array([u_aligned]), platt_g2)[0])
                        passed = math.isfinite(p_cal) and p_cal >= tau2
                    if passed:
                        stopped_ckpt = c
                        break
                    else:
                        n_hit = 0

        # Update running target stats AFTER request finishes (strictly causal)
        if collected_anchor_logit is not None:
            anchor_logits.append(collected_anchor_logit)

        n_g1_g2_calls += req_g1_calls
        n_dedup_total_calls += len(queried_positions)

        if stopped_ckpt is not None:
            outcomes.append(
                {
                    "corr": int(stopped_ckpt["y_ckpt_corr"]),
                    "total_tokens": int(stopped_ckpt["thinking_token_pos"]) + int(stopped_ckpt["trial_tokens_with_fmt"]),
                    "calls": len(queried_positions),
                    "g1_calls": req_g1_calls,
                    "early_stopped": 1,
                }
            )
        else:
            outcomes.append(
                {
                    "corr": t["ref_corr"],
                    "total_tokens": t["ref_total"],
                    "calls": len(queried_positions),
                    "g1_calls": req_g1_calls,
                    "early_stopped": 0,
                }
            )

    n = len(traces)
    ref_acc = float(np.mean([t["ref_corr"] for t in traces]) * 100.0)
    pol_acc = float(np.mean([o["corr"] for o in outcomes]) * 100.0)
    ref_tok = float(np.sum([t["ref_total"] for t in traces]))
    pol_tok = float(np.sum([o["total_tokens"] for o in outcomes]))
    fs_pct = float(np.mean([1.0 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0.0 for o in outcomes]) * 100.0)
    return {
        "n_requests": n,
        "n_short_lt_anchor": n_short,
        "n_warmup_failclosed": n_warmup,
        "acc_pct": round(pol_acc, 2),
        "delta_pp": round(pol_acc - ref_acc, 2),
        "save_pct": round((1.0 - pol_tok / max(ref_tok, 1.0)) * 100.0, 2),
        "fs_pct": round(fs_pct, 2),
        "mean_anchor_calls": round(n_anchor_calls / max(n, 1), 2),
        "mean_g1_g2_calls": round(n_g1_g2_calls / max(n, 1), 2),
        "mean_total_dedup_calls": round(n_dedup_total_calls / max(n, 1), 2),
    }


def main() -> None:
    args = parse_args()
    kt1_probe = Path(args.kt1_probe_dir)
    kt1_feat = Path(args.kt1_feat_dir)
    md_probe = Path(args.md_probe_dir)
    md_feat = Path(args.md_feat_dir)

    feat_manifest = json.loads((kt1_feat / "manifest.json").read_text(encoding="utf-8"))
    full_attn_layers = list(feat_manifest["full_attn_layers"])
    plan_c_cols = (
        [f"L{l}_{m}" for l in full_attn_layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
        + [f"L{l}_{m}" for l in full_attn_layers for m in ("depth_drift", "step_drift")]
        + [f"L{l}_cache_sim_max" for l in full_attn_layers]
    )
    print(f"Plan C exact feature count: {len(plan_c_cols)} ({len(full_attn_layers)} layers x 7 stats)", flush=True)

    # Load all math splits (with hidden states for LYNX position-stratified AUROC)
    tr_traces, tr_h = load_split_merged(kt1_probe, kt1_feat, "train", load_hidden=True)
    cal_traces, cal_h = load_split_merged(kt1_probe, kt1_feat, "calibration", load_hidden=True)
    test_splits = {}
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        test_splits[sp] = load_split_merged(kt1_probe, kt1_feat, sp, load_hidden=True)

    # --- Fit Gate 1 (Plan C), Length-Only Gate 1, Gate 2 Platt, and LYNX MLP strictly on train/cal ---
    def get_grid_xy(traces):
        xs, xlen, ys = [], [], []
        for t in traces:
            for c in t["ckpts"]:
                if c.get("is_grid_256") and "y_stable_256" in c:
                    xs.append([float(c.get(col, 0.0)) for col in plan_c_cols])
                    xlen.append(make_len_features(int(c["thinking_token_pos"])))
                    ys.append(int(c["y_stable_256"]))
        return (
            np.nan_to_num(np.array(xs, dtype=np.float64)),
            np.nan_to_num(np.array(xlen, dtype=np.float64)),
            np.array(ys, dtype=np.int64),
        )

    x_tr_g1, x_tr_len, y_tr_g1 = get_grid_xy(tr_traces)
    x_cal_g1, x_cal_len, y_cal_g1 = get_grid_xy(cal_traces)

    eps = 1e-6
    scaler_g1 = StandardScaler().fit(x_tr_g1)
    clf_g1 = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_g1.fit(scaler_g1.transform(x_tr_g1), y_tr_g1)
    p_cal_raw = np.clip(clf_g1.predict_proba(scaler_g1.transform(x_cal_g1))[:, 1], eps, 1.0 - eps)
    platt_g1 = fit_positive_platt(np.log(p_cal_raw / (1.0 - p_cal_raw)), y_cal_g1)

    scaler_len = StandardScaler().fit(x_tr_len)
    clf_len = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_len.fit(scaler_len.transform(x_tr_len), y_tr_g1)
    p_cal_len_raw = np.clip(clf_len.predict_proba(scaler_len.transform(x_cal_len))[:, 1], eps, 1.0 - eps)
    platt_len = fit_positive_platt(np.log(p_cal_len_raw / (1.0 - p_cal_len_raw)), y_cal_g1)

    # Gate 2 Platt (seed 42) + Pooled U0 calibration set
    cal_grid = [c for t in cal_traces for c in t["ckpts"] if c.get("is_grid_256")]
    y_cal_corr = np.array([int(c["y_ckpt_corr"]) for c in cal_grid], dtype=np.int64)
    logits_cal_s42 = np.array([float(c["logit_s42"]) for c in cal_grid], dtype=np.float64)
    platt_g2_s42 = fit_positive_platt(logits_cal_s42, y_cal_corr)
    u0_sorted = np.sort(logits_cal_s42[y_cal_corr == 0])

    # Length-only checkpoint correctness predictor (for P1-2 position-stratified AUROC comparison)
    x_tr_corr_len = np.array(
        [make_len_features(int(c["thinking_token_pos"])) for t in tr_traces for c in t["ckpts"] if c.get("is_grid_256")],
        dtype=np.float64,
    )
    y_tr_corr = np.array(
        [int(c["y_ckpt_corr"]) for t in tr_traces for c in t["ckpts"] if c.get("is_grid_256")], dtype=np.int64
    )
    scaler_corr_len = StandardScaler().fit(x_tr_corr_len)
    clf_corr_len = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_corr_len.fit(scaler_corr_len.transform(x_tr_corr_len), y_tr_corr)

    # LYNX MLP (same as eval_6families)
    def get_refl_hidden_xy(traces, h_mat):
        idxs, ys = [], []
        for t in traces:
            for c in t["ckpts"]:
                if c.get("is_native_refl"):
                    idxs.append(int(c["hidden_row_idx"]))
                    ys.append(int(c["y_ckpt_corr"]))
        return h_mat[idxs], np.array(ys, dtype=np.int64)

    x_tr_ly, y_tr_ly = get_refl_hidden_xy(tr_traces, tr_h)
    x_cal_ly, y_cal_ly = get_refl_hidden_xy(cal_traces, cal_h)
    scaler_ly = StandardScaler().fit(x_tr_ly)
    lynx_mlp = MLPClassifier(
        hidden_layer_sizes=(256, 64),
        activation="relu",
        alpha=1e-2,
        batch_size=256,
        max_iter=40,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    lynx_mlp.fit(scaler_ly.transform(x_tr_ly), y_tr_ly)
    p_cal_ly_raw = np.clip(lynx_mlp.predict_proba(scaler_ly.transform(x_cal_ly))[:, 1], eps, 1.0 - eps)
    platt_ly = fit_positive_platt(np.log(p_cal_ly_raw / (1.0 - p_cal_ly_raw)), y_cal_ly)

    def annotate(traces, h_mat=None, logit_col="logit_s42"):
        g_ckpts = [c for t in traces for c in t["ckpts"] if c.get("is_grid_256")]
        if g_ckpts:
            xg = np.nan_to_num(np.array([[float(c.get(col, 0.0)) for col in plan_c_cols] for c in g_ckpts], dtype=np.float64))
            pr = np.clip(clf_g1.predict_proba(scaler_g1.transform(xg))[:, 1], eps, 1.0 - eps)
            pc = apply_platt(np.log(pr / (1.0 - pr)), platt_g1)

            xl = np.array([make_len_features(int(c["thinking_token_pos"])) for c in g_ckpts], dtype=np.float64)
            prl = np.clip(clf_len.predict_proba(scaler_len.transform(xl))[:, 1], eps, 1.0 - eps)
            pcl = apply_platt(np.log(prl / (1.0 - prl)), platt_len)

            p_corr_l = clf_corr_len.predict_proba(scaler_corr_len.transform(xl))[:, 1]
            for c, v1, vl, vcl in zip(g_ckpts, pc, pcl, p_corr_l):
                c["p_ch1"] = float(v1)
                c["p_len"] = float(vl)
                c["p_corr_len"] = float(vcl)

        all_ckpts = [c for t in traces for c in t["ckpts"]]
        if all_ckpts:
            for c in all_ckpts:
                if logit_col in c:
                    c["p_ch2_s42"] = float(apply_platt(np.array([float(c[logit_col])]), platt_g2_s42)[0])
            if h_mat is not None:
                h_idxs = [int(c["hidden_row_idx"]) for c in all_ckpts]
                pl_raw = np.clip(lynx_mlp.predict_proba(scaler_ly.transform(h_mat[h_idxs]))[:, 1], eps, 1.0 - eps)
                pl_cal = apply_platt(np.log(pl_raw / (1.0 - pl_raw)), platt_ly)
                for c, plv in zip(all_ckpts, pl_cal):
                    c["p_lynx"] = float(plv)

    annotate(tr_traces, tr_h)
    annotate(cal_traces, cal_h)
    for sp in test_splits:
        annotate(test_splits[sp][0], test_splits[sp][1])

    # =========================================================================
    # MODULE 0: EXACT SPLIT & LABELING ACCOUNTING (P1-2 & P1-3)
    # =========================================================================
    split_accounting = {}
    for name, trs in [("train", tr_traces), ("calibration", cal_traces)] + [(sp, test_splits[sp][0]) for sp in test_splits]:
        g_ck = [c for t in trs for c in t["ckpts"] if c.get("is_grid_256")]
        r_ck = [c for t in trs for c in t["ckpts"] if c.get("is_native_refl")]
        n_none = sum(1 for c in g_ck if c.get("probe_answer") is None)
        n_last_stab = sum(1 for t in trs for c in ([x for x in t["ckpts"] if x.get("is_grid_256")][-1:]) if c.get("y_stable_256") == 1)
        n_with_grid = sum(1 for t in trs if any(c.get("is_grid_256") for c in t["ckpts"]))
        split_accounting[name] = {
            "n_traces": len(trs),
            "n_roots": len({t["root_id"] for t in trs}),
            "n_closed": sum(1 for t in trs if t["has_end_tag"]),
            "close_pct": round(sum(1 for t in trs if t["has_end_tag"]) / max(len(trs), 1) * 100.0, 2),
            "n_grid_256_ckpts": len(g_ck),
            "n_native_refl_ckpts": len(r_ck),
            "n_total_union_ckpts": sum(len(t["ckpts"]) for t in trs),
            "n_grid_invalid_answer": n_none,
            "pct_grid_invalid_answer": round(n_none / max(len(g_ck), 1) * 100.0, 2),
            "pct_last_grid_stable": round(n_last_stab / max(n_with_grid, 1) * 100.0, 2),
        }

    # =========================================================================
    # MODULE 1 (P0-1): TRAJECTORY-MAX CONFORMAL + POOLED ALPHA + 2x3 ATTRIBUTION
    # =========================================================================
    n0_pooled = len(u0_sorted)
    min_p_pooled = 1.0 / (n0_pooled + 1.0)
    k_star_by_alpha = {}
    for a in (0.05, 0.10, 0.15):
        # smallest k where a*(1-0.5)*0.5^(k-1) < min_p_pooled
        k = 1
        while a * 0.5 * (0.5 ** (k - 1)) >= min_p_pooled:
            k += 1
        k_star_by_alpha[f"alpha_{a:.2f}"] = {
            "first_unreachable_k": k,
            "alpha_at_k_minus_1": round(a * 0.5 * (0.5 ** max(k - 2, 0)), 6),
            "alpha_at_k": round(a * 0.5 * (0.5 ** (k - 1)), 6),
        }

    p01_diagnostics = {
        "n_cal_grid_ckpts": len(cal_grid),
        "n0_wrong_cal_ckpts": n0_pooled,
        "n_cal_roots": len({t["root_id"] for t in cal_traces}),
        "min_achievable_p_pooled": round(min_p_pooled, 6),
        "pooled_k_star_rho0.5": k_star_by_alpha,
        "g1_platt": [round(platt_g1[0], 4), round(platt_g1[1], 4)],
        "g2_s42_platt": [round(platt_g2_s42[0], 4), round(platt_g2_s42[1], 4)],
    }

    # Calibrate Trajectory-Max Conformal (single_rollout=exact exchangeable & root_max=conservative)
    sched_defs = {
        "OTV_Every": ("otv_every", {}),
        "Periodic_1024": ("periodic", {"period": 1024}),
        "DualGate": ("dualgate", {"tau1": 0.70, "w": 2}),
    }
    tm_cals: dict[str, dict] = {}
    for sname, (s_type, skw) in sched_defs.items():
        tm_cals[sname] = {}
        for rmode in ("single_rollout", "root_max"):
            tm_cals[sname][rmode] = {}
            for a in (0.05, 0.10, 0.15):
                tm_cals[sname][rmode][f"a{a:.2f}"] = calibrate_trajectory_max(
                    cal_traces, s_type, sched_kwargs=skw, alpha=a, root_mode=rmode
                )

    # Evaluate full attribution matrix on all 3 math test splits
    p01_attribution: dict[str, dict] = {}
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        trs = test_splits[sp][0]
        p01_attribution[sp] = {}
        dg_fixed_out = eval_with_decision_rule(trs, "dualgate", "fixed", sched_kwargs={"tau1": 0.70, "w": 2})
        for sname, (s_type, skw) in sched_defs.items():
            # Fixed tau=0.85
            out_fix = eval_with_decision_rule(trs, s_type, "fixed", sched_kwargs=skw)
            p01_attribution[sp][f"{sname}__Fixed_0.85"] = summarize_outcomes(trs, out_fix, args.n_boot, args.seed)
            # Pooled Alpha (0.10, 0.15)
            for a in (0.10, 0.15):
                out_pa = eval_with_decision_rule(
                    trs, s_type, "pooled_alpha", sched_kwargs=skw, u0_sorted=u0_sorted, alpha=a, rho=0.5
                )
                p01_attribution[sp][f"{sname}__PooledAlpha_{a:.2f}"] = summarize_outcomes(trs, out_pa, args.n_boot, args.seed)
            # Trajectory-Max Conformal (single_rollout exact & root_max conservative)
            for rmode in ("single_rollout", "root_max"):
                for a in (0.05, 0.10, 0.15):
                    q = tm_cals[sname][rmode][f"a{a:.2f}"]["quantile"]
                    out_tm = eval_with_decision_rule(trs, s_type, "tm_conformal", sched_kwargs=skw, tm_quantile=q)
                    rec = summarize_outcomes(trs, out_tm, args.n_boot, args.seed)
                    rec["tm_quantile"] = round(q, 4) if math.isfinite(q) else "inf"
                    p01_attribution[sp][f"{sname}__TM_{rmode}_{a:.2f}"] = rec

        # Direct paired comparison: DualGate Alpha vs Periodic-1024 Alpha & TM-Conformal DualGate vs TM-Conformal OTV/Periodic
        for a in (0.10, 0.15):
            dg_tm = eval_with_decision_rule(
                trs, "dualgate", "tm_conformal", sched_kwargs={"tau1": 0.70, "w": 2},
                tm_quantile=tm_cals["DualGate"]["single_rollout"][f"a{a:.2f}"]["quantile"],
            )
            otv_tm = eval_with_decision_rule(
                trs, "otv_every", "tm_conformal", sched_kwargs={},
                tm_quantile=tm_cals["OTV_Every"]["single_rollout"][f"a{a:.2f}"]["quantile"],
            )
            per_tm = eval_with_decision_rule(
                trs, "periodic", "tm_conformal", sched_kwargs={"period": 1024},
                tm_quantile=tm_cals["Periodic_1024"]["single_rollout"][f"a{a:.2f}"]["quantile"],
            )
            p01_attribution[sp][f"PAIRED_OTV_minus_DG__TM_single_{a:.2f}"] = paired_compare_vs_dg(trs, otv_tm, dg_tm, args.n_boot, args.seed)
            p01_attribution[sp][f"PAIRED_Per1024_minus_DG__TM_single_{a:.2f}"] = paired_compare_vs_dg(trs, per_tm, dg_tm, args.n_boot, args.seed)

            dg_pa = eval_with_decision_rule(
                trs, "dualgate", "pooled_alpha", sched_kwargs={"tau1": 0.70, "w": 2}, u0_sorted=u0_sorted, alpha=a, rho=0.5
            )
            per_pa = eval_with_decision_rule(
                trs, "periodic", "pooled_alpha", sched_kwargs={"period": 1024}, u0_sorted=u0_sorted, alpha=a, rho=0.5
            )
            p01_attribution[sp][f"PAIRED_Per1024_minus_DG__PooledAlpha_{a:.2f}"] = paired_compare_vs_dg(trs, per_pa, dg_pa, args.n_boot, args.seed)

    print("\n=== MODULE 1 (P0-1) SUMMARY ===", flush=True)
    print("Diagnostics:", json.dumps(p01_diagnostics, indent=2), flush=True)
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        print(f"\n--- {sp} ---", flush=True)
        for k in (
            "OTV_Every__Fixed_0.85", "Periodic_1024__Fixed_0.85", "DualGate__Fixed_0.85",
            "OTV_Every__PooledAlpha_0.15", "Periodic_1024__PooledAlpha_0.15", "DualGate__PooledAlpha_0.15",
            "OTV_Every__TM_single_rollout_0.10", "Periodic_1024__TM_single_rollout_0.10", "DualGate__TM_single_rollout_0.10",
            "OTV_Every__TM_single_rollout_0.15", "Periodic_1024__TM_single_rollout_0.15", "DualGate__TM_single_rollout_0.15",
            "DualGate__TM_root_max_0.15",
        ):
            r = p01_attribution[sp][k]
            print(
                f"  {k:38s} | Acc={r['acc_pct']:5.2f}% ({r['delta_pp']:+5.2f} {r['ci95_pp']}) | Save={r['save_pct']:5.2f}% | Calls={r['mean_calls']:5.2f} | FS={r['fs_pct']:4.2f}% (Cond={r['cond_fs_pct']:4.1f}%) | C->W={r['c_to_w']} W->C={r['w_to_c']}",
                flush=True,
            )

    # =========================================================================
    # MODULE 2 (P0-2): EQUAL-CALL & EQUAL-RISK SAME-VERIFIER SCHEDULER CONTROL
    # =========================================================================
    # Build candidate pool per scheduler family on calibration split (frozen Gate 2 fixed tau2=0.85)
    dg_cal_out = eval_with_decision_rule(cal_traces, "dualgate", "fixed", sched_kwargs={"tau1": 0.70, "w": 2})
    dg_cal_sum = summarize_outcomes(cal_traces, dg_cal_out, n_boot=500, seed=42)
    target_cal_calls = dg_cal_sum["mean_calls"]
    target_cal_fs = dg_cal_sum["fs_pct"]

    candidate_specs: dict[str, list[tuple[str, str, dict]]] = {
        "Periodic": [(f"P={p}", "periodic", {"period": p}) for p in (256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 4096)],
        "Delayed_Periodic": [
            (f"L={ls},P={p}", "delayed_periodic", {"l_start": ls, "period": p})
            for ls in (512, 768, 1024, 1280, 1536, 2048, 2560, 3072)
            for p in (256, 512, 768, 1024, 1536, 2048)
        ],
        "Random": [(f"q={q:.2f}", "random", {"rand_prob": q}) for q in np.linspace(0.05, 1.0, 20)],
        "Natural_Cue": [(f"step={st}", "native_refl", {"refl_step": st}) for st in (1, 2, 3, 4, 5, 6, 8, 10)],
        "Length_Only": [
            (f"w={ww},t={tl:.2f}", "length_only", {"w": ww, "len_tau": round(float(tl), 2)})
            for ww in (1, 2)
            for tl in np.linspace(0.10, 0.95, 18)
        ],
    }

    def eval_sched_avg(traces, s_type, skw, mode="fixed", tm_q=None):
        if s_type == "random":
            # Average metrics over 20 seeds (and keep seed 42 for representative paired CI + 20-seed mean)
            outs = [eval_with_decision_rule(traces, s_type, mode, sched_kwargs=skw, tm_quantile=tm_q, rand_seed=100 + i) for i in range(20)]
            return outs
        return [eval_with_decision_rule(traces, s_type, mode, sched_kwargs=skw, tm_quantile=tm_q)]

    cal_selected_call: dict[str, dict] = {}
    cal_selected_fs: dict[str, dict] = {}
    for fam, specs in candidate_specs.items():
        best_c = None
        best_f = None
        for label, s_type, skw in specs:
            outs = eval_sched_avg(cal_traces, s_type, skw)
            avg_calls = float(np.mean([np.mean([o["calls"] for o in oo]) for oo in outs]))
            avg_fs = float(np.mean([np.mean([100.0 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0.0 for o in oo]) for oo in outs]))
            ref_tok_cal = float(np.sum([t["ref_total"] for t in cal_traces]))
            avg_save = float(np.mean([(1.0 - np.sum([o["total_tokens"] for o in oo]) / ref_tok_cal) * 100.0 for oo in outs]))
            avg_acc = float(np.mean([np.mean([o["corr"] for o in oo]) * 100.0 for oo in outs]))

            # Match calls: minimize |avg_calls - target_cal_calls|, tie-break by save
            c_key = (abs(avg_calls - target_cal_calls), -avg_save)
            if best_c is None or c_key < best_c[0]:
                best_c = (c_key, {"label": label, "s_type": s_type, "skw": skw, "cal_calls": round(avg_calls, 2), "cal_fs": round(avg_fs, 2), "cal_save": round(avg_save, 2), "cal_acc": round(avg_acc, 2)})

            # Match FS%: minimize |avg_fs - target_cal_fs|, tie-break by save
            f_key = (abs(avg_fs - target_cal_fs), -avg_save)
            if best_f is None or f_key < best_f[0]:
                best_f = (f_key, {"label": label, "s_type": s_type, "skw": skw, "cal_calls": round(avg_calls, 2), "cal_fs": round(avg_fs, 2), "cal_save": round(avg_save, 2), "cal_acc": round(avg_acc, 2)})
        cal_selected_call[fam] = best_c[1]
        cal_selected_fs[fam] = best_f[1]

    p02_matched: dict[str, Any] = {
        "cal_target_dualgate": {
            "cal_calls": target_cal_calls,
            "cal_fs_pct": target_cal_fs,
            "cal_save_pct": dg_cal_sum["save_pct"],
            "cal_acc_pct": dg_cal_sum["acc_pct"],
        },
        "cal_selected_equal_call": cal_selected_call,
        "cal_selected_equal_fs": cal_selected_fs,
        "test_results_cal_matched": {},
        "test_results_per_dataset_oracle_matched": {},
    }

    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        trs = test_splits[sp][0]
        dg_out = eval_with_decision_rule(trs, "dualgate", "fixed", sched_kwargs={"tau1": 0.70, "w": 2})
        dg_sum = summarize_outcomes(trs, dg_out, args.n_boot, args.seed)
        p02_matched["test_results_cal_matched"][sp] = {"DualGate": dg_sum, "equal_call": {}, "equal_fs": {}}
        p02_matched["test_results_per_dataset_oracle_matched"][sp] = {"DualGate": dg_sum, "equal_call": {}, "equal_fs": {}}

        for regime, sel_map in (("equal_call", cal_selected_call), ("equal_fs", cal_selected_fs)):
            for fam, cfg in sel_map.items():
                outs = eval_sched_avg(trs, cfg["s_type"], cfg["skw"])
                if len(outs) == 1:
                    s = summarize_outcomes(trs, outs[0], args.n_boot, args.seed)
                    p_vs = paired_compare_vs_dg(trs, outs[0], dg_out, args.n_boot, args.seed)
                else:
                    # 20-seed average for random scheduler
                    sums = [summarize_outcomes(trs, oo, n_boot=500, seed=42) for oo in outs]
                    s = {
                        "acc_pct": round(float(np.mean([x["acc_pct"] for x in sums])), 2),
                        "delta_pp": round(float(np.mean([x["delta_pp"] for x in sums])), 2),
                        "save_pct": round(float(np.mean([x["save_pct"] for x in sums])), 2),
                        "mean_calls": round(float(np.mean([x["mean_calls"] for x in sums])), 2),
                        "fs_pct": round(float(np.mean([x["fs_pct"] for x in sums])), 2),
                        "cond_fs_pct": round(float(np.mean([x["cond_fs_pct"] for x in sums])), 2),
                    }
                    p_vs = paired_compare_vs_dg(trs, outs[0], dg_out, args.n_boot, args.seed)
                p02_matched["test_results_cal_matched"][sp][regime][fam] = {
                    "config": cfg["label"],
                    "cal_calls": cfg["cal_calls"],
                    "cal_fs": cfg["cal_fs"],
                    "metrics": s,
                    "vs_dualgate": p_vs,
                    "test_call_gap": round(s["mean_calls"] - dg_sum["mean_calls"], 2),
                    "test_fs_gap_pp": round(s["fs_pct"] - dg_sum["fs_pct"], 2),
                }

        # Per-dataset oracle-matched (strongest possible baseline matching on each test set directly)
        for fam, specs in candidate_specs.items():
            best_c = None
            best_f = None
            for label, s_type, skw in specs:
                outs = eval_sched_avg(trs, s_type, skw)
                avg_calls = float(np.mean([np.mean([o["calls"] for o in oo]) for oo in outs]))
                avg_fs = float(np.mean([np.mean([100.0 if (o["early_stopped"] == 1 and o["corr"] == 0) else 0.0 for o in oo]) for oo in outs]))
                ref_tok_t = float(np.sum([t["ref_total"] for t in trs]))
                avg_save = float(np.mean([(1.0 - np.sum([o["total_tokens"] for o in oo]) / ref_tok_t) * 100.0 for oo in outs]))
                # Equal call: calls <= dg_calls + 0.15 if possible, else closest
                c_key = (abs(avg_calls - dg_sum["mean_calls"]), -avg_save)
                if best_c is None or c_key < best_c[0]:
                    best_c = (c_key, label, s_type, skw, outs)
                f_key = (abs(avg_fs - dg_sum["fs_pct"]), -avg_save)
                if best_f is None or f_key < best_f[0]:
                    best_f = (f_key, label, s_type, skw, outs)
            for regime, best_t in (("equal_call", best_c), ("equal_fs", best_f)):
                _, label, s_type, skw, outs = best_t
                s = summarize_outcomes(trs, outs[0], args.n_boot, args.seed)
                if len(outs) > 1:
                    sums = [summarize_outcomes(trs, oo, n_boot=500, seed=42) for oo in outs]
                    s["acc_pct"] = round(float(np.mean([x["acc_pct"] for x in sums])), 2)
                    s["save_pct"] = round(float(np.mean([x["save_pct"] for x in sums])), 2)
                    s["mean_calls"] = round(float(np.mean([x["mean_calls"] for x in sums])), 2)
                    s["fs_pct"] = round(float(np.mean([x["fs_pct"] for x in sums])), 2)
                p_vs = paired_compare_vs_dg(trs, outs[0], dg_out, args.n_boot, args.seed)
                p02_matched["test_results_per_dataset_oracle_matched"][sp][regime][fam] = {
                    "config": label,
                    "metrics": s,
                    "vs_dualgate": p_vs,
                    "test_call_gap": round(s["mean_calls"] - dg_sum["mean_calls"], 2),
                    "test_fs_gap_pp": round(s["fs_pct"] - dg_sum["fs_pct"], 2),
                }

    print("\n=== MODULE 2 (P0-2) CAL-MATCHED EQUAL-CALL & EQUAL-FS SUMMARY ===", flush=True)
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        dg_s = p02_matched["test_results_cal_matched"][sp]["DualGate"]
        print(f"\n--- {sp} | DualGate: Acc={dg_s['acc_pct']}% Save={dg_s['save_pct']}% Calls={dg_s['mean_calls']} FS={dg_s['fs_pct']}% ---", flush=True)
        for regime in ("equal_call", "equal_fs"):
            print(f"  [{regime} (cal-tuned)]", flush=True)
            for fam, v in p02_matched["test_results_cal_matched"][sp][regime].items():
                m = v["metrics"]
                vs = v["vs_dualgate"]
                print(
                    f"    {fam:17s} ({v['config']:12s}) | Acc={m['acc_pct']:5.2f}% (dDG={vs['diff_acc_pp']:+5.2f} {vs['diff_acc_ci95']}) | Save={m['save_pct']:5.2f}% (dDG={vs['diff_save_pp']:+5.2f} {vs['diff_save_ci95']}) | Calls={m['mean_calls']:5.2f} | FS={m['fs_pct']:4.2f}%",
                    flush=True,
                )

    # Also test Equal-Call & Equal-Risk under Trajectory-Max Conformal (alpha=0.15) for ALL schedulers!
    p02_tm_comparison: dict[str, dict] = {}
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        p02_tm_comparison[sp] = {}
    tm_sched_pool = {
        "DualGate": ("dualgate", {"tau1": 0.70, "w": 2}),
        "OTV_Every": ("otv_every", {}),
        "Periodic_1024": ("periodic", {"period": 1024}),
        "Periodic_cal_call": (cal_selected_call["Periodic"]["s_type"], cal_selected_call["Periodic"]["skw"]),
        "DelayedPer_cal_call": (cal_selected_call["Delayed_Periodic"]["s_type"], cal_selected_call["Delayed_Periodic"]["skw"]),
        "LengthOnly_cal_call": (cal_selected_call["Length_Only"]["s_type"], cal_selected_call["Length_Only"]["skw"]),
        "NatCue_cal_call": (cal_selected_call["Natural_Cue"]["s_type"], cal_selected_call["Natural_Cue"]["skw"]),
    }
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        trs = test_splits[sp][0]
        dg_q15 = calibrate_trajectory_max(cal_traces, "dualgate", sched_kwargs={"tau1": 0.70, "w": 2}, alpha=0.15, root_mode="single_rollout")["quantile"]
        dg_out_tm = eval_with_decision_rule(trs, "dualgate", "tm_conformal", sched_kwargs={"tau1": 0.70, "w": 2}, tm_quantile=dg_q15)
        for name, (s_type, skw) in tm_sched_pool.items():
            q15 = calibrate_trajectory_max(cal_traces, s_type, sched_kwargs=skw, alpha=0.15, root_mode="single_rollout")["quantile"]
            out_tm = eval_with_decision_rule(trs, s_type, "tm_conformal", sched_kwargs=skw, tm_quantile=q15)
            p02_tm_comparison[sp][name] = {
                "tm_q15": round(q15, 4) if math.isfinite(q15) else "inf",
                "metrics": summarize_outcomes(trs, out_tm, args.n_boot, args.seed),
                "vs_dualgate": paired_compare_vs_dg(trs, out_tm, dg_out_tm, args.n_boot, args.seed),
            }

    print("\n=== MODULE 2B: ALL SCHEDULERS UNDER TRAJECTORY-MAX CONFORMAL (alpha=0.15) ===", flush=True)
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        print(f"--- {sp} ---", flush=True)
        for name, v in p02_tm_comparison[sp].items():
            m = v["metrics"]
            vs = v["vs_dualgate"]
            print(
                f"  {name:22s} | Acc={m['acc_pct']:5.2f}% (dDG={vs['diff_acc_pp']:+5.2f} {vs['diff_acc_ci95']}) | Save={m['save_pct']:5.2f}% (dDG={vs['diff_save_pp']:+5.2f} {vs['diff_save_ci95']}) | Calls={m['mean_calls']:5.2f} | FS={m['fs_pct']:4.2f}%",
                flush=True,
            )

    # =========================================================================
    # MODULE 3 (P0-4): U-ADA COMPLETE ACCOUNTING & ORDER PERMUTATION AUDIT
    # =========================================================================
    # Source early-anchor statistics from math calibration split
    src_256 = np.array([float(c["logit_s42"]) for t in cal_traces for c in t["ckpts"] if c.get("is_grid_256") and int(c["thinking_token_pos"]) == 256])
    src_512 = np.array([float(c["logit_s42"]) for t in cal_traces for c in t["ckpts"] if c.get("is_grid_256") and int(c["thinking_token_pos"]) == 512])
    src_mu_256, src_sd_256 = float(src_256.mean()), float(src_256.std(ddof=1))
    src_mu_512, src_sd_512 = float(src_512.mean()), float(src_512.std(ddof=1))
    dg_q10 = tm_cals["DualGate"]["single_rollout"]["a0.10"]["quantile"]

    ood_splits = {}
    for sp in ("mbpp_test_200", "humaneval_164", "livecodebench_v5_120", "mmlu_pro_300"):
        trs, _ = load_split_merged(md_probe, md_feat, sp, load_hidden=False)
        annotate(trs, None, logit_col="logit_math_zs")
        ood_splits[sp] = trs

    def eval_uada_permutations(trs: list[dict], *, n_perms: int = 20, **kw) -> dict[str, Any]:
        runs = []
        for s in range(n_perms):
            rng_p = np.random.default_rng(1000 + s)
            perm_idx = rng_p.permutation(len(trs))
            perm_trs = [trs[i] for i in perm_idx]
            runs.append(run_uada_stream(perm_trs, **kw))
        orig = run_uada_stream(trs, **kw)
        agg = {"original_order": orig}
        for field in ("acc_pct", "delta_pp", "save_pct", "fs_pct", "mean_anchor_calls", "mean_g1_g2_calls", "mean_total_dedup_calls"):
            vals = [r[field] for r in runs]
            agg[f"perm20_{field}_mean"] = round(float(np.mean(vals)), 2)
            agg[f"perm20_{field}_std"] = round(float(np.std(vals)), 2)
        agg["n_requests"] = orig["n_requests"]
        agg["n_short_lt_anchor"] = orig["n_short_lt_anchor"]
        return agg

    p04_uada: dict[str, Any] = {
        "source_early_stats": {
            "t256_n": len(src_256), "t256_mu": round(src_mu_256, 4), "t256_sd": round(src_sd_256, 4),
            "t512_n": len(src_512), "t512_mu": round(src_mu_512, 4), "t512_sd": round(src_sd_512, 4),
        },
        "per_domain": {},
    }
    for sp, trs in ood_splits.items():
        p04_uada["per_domain"][sp] = {
            "continuous_256_fixed": eval_uada_permutations(
                trs, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=False, use_tm=False
            ),
            "frozen20_256_fixed": eval_uada_permutations(
                trs, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=True, use_tm=False
            ),
            "continuous_256_tm010": eval_uada_permutations(
                trs, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=False, use_tm=True, tm_quantile=dg_q10
            ),
            "frozen20_256_tm010": eval_uada_permutations(
                trs, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=True, use_tm=True, tm_quantile=dg_q10
            ),
            "continuous_512_fixed": eval_uada_permutations(
                trs, src_mu=src_mu_512, src_sd=src_sd_512, platt_g2=platt_g2_s42, anchor_pos=512, freeze_after_warmup=False, use_tm=False
            ),
        }

    # Mixed 4-domain OOD stream (all 742 requests interleaved randomly!)
    mixed_ood = [t for sp in ("mbpp_test_200", "humaneval_164", "livecodebench_v5_120", "mmlu_pro_300") for t in ood_splits[sp]]
    p04_uada["mixed_4domain_stream"] = {
        "continuous_256_fixed": eval_uada_permutations(
            mixed_ood, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=False, use_tm=False
        ),
        "frozen20_256_fixed": eval_uada_permutations(
            mixed_ood, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=True, use_tm=False
        ),
        "continuous_256_tm010": eval_uada_permutations(
            mixed_ood, src_mu=src_mu_256, src_sd=src_sd_256, platt_g2=platt_g2_s42, anchor_pos=256, freeze_after_warmup=False, use_tm=True, tm_quantile=dg_q10
        ),
    }

    print("\n=== MODULE 3 (P0-4) U-ADA ACCOUNTING & PERMUTATIONS ===", flush=True)
    for sp, d in p04_uada["per_domain"].items():
        print(f"--- {sp} (N={d['continuous_256_fixed']['n_requests']}, short<256={d['continuous_256_fixed']['n_short_lt_anchor']}) ---", flush=True)
        for cfg_name, r in d.items():
            print(
                f"  {cfg_name:22s} | Acc={r['perm20_acc_pct_mean']:5.2f}±{r['perm20_acc_pct_std']:4.2f}% (d={r['perm20_delta_pp_mean']:+5.2f}) | Save={r['perm20_save_pct_mean']:5.2f}±{r['perm20_save_pct_std']:4.2f}% | Anchor={r['perm20_mean_anchor_calls_mean']:4.2f} + G1={r['perm20_mean_g1_g2_calls_mean']:4.2f} => Tot={r['perm20_mean_total_dedup_calls_mean']:4.2f} | FS={r['perm20_fs_pct_mean']:4.2f}%",
                flush=True,
            )
    print("--- mixed_4domain_stream (N=742) ---", flush=True)
    for cfg_name, r in p04_uada["mixed_4domain_stream"].items():
        print(
            f"  {cfg_name:22s} | Acc={r['perm20_acc_pct_mean']:5.2f}±{r['perm20_acc_pct_std']:4.2f}% (d={r['perm20_delta_pp_mean']:+5.2f}) | Save={r['perm20_save_pct_mean']:5.2f}±{r['perm20_save_pct_std']:4.2f}% | TotCalls={r['perm20_mean_total_dedup_calls_mean']:4.2f} | FS={r['perm20_fs_pct_mean']:4.2f}%",
            flush=True,
        )

    # =========================================================================
    # MODULE 4 (P1-2): POSITION-STRATIFIED AUROC, G1-SUBSET CAL, TRUNCATION BIAS
    # =========================================================================
    buckets = [(256, 512), (768, 1536), (1792, 3072), (3328, 5120), (5376, 8192)]
    p12_analysis: dict[str, Any] = {}

    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        trs = test_splits[sp][0]
        g_ckpts = [c for t in trs for c in t["ckpts"] if c.get("is_grid_256")]

        # 4a. Position-stratified AUROC
        strat = {}
        for lo, hi in buckets:
            sub = [c for c in g_ckpts if lo <= int(c["thinking_token_pos"]) <= hi]
            y_st = np.array([int(c["y_stable_256"]) for c in sub]) if sub else np.array([])
            y_co = np.array([int(c["y_ckpt_corr"]) for c in sub]) if sub else np.array([])
            bkey = f"{lo}-{hi}"
            strat[bkey] = {
                "n": len(sub),
                "pos_rate_stable": round(float(y_st.mean()), 3) if len(y_st) else None,
                "pos_rate_corr": round(float(y_co.mean()), 3) if len(y_co) else None,
                "g1_planC_auroc": round(float(roc_auc_score(y_st, [c["p_ch1"] for c in sub])) * 100.0, 2) if len(np.unique(y_st)) == 2 else None,
                "g1_len_auroc": round(float(roc_auc_score(y_st, [c["p_len"] for c in sub])) * 100.0, 2) if len(np.unique(y_st)) == 2 else None,
                "g2_kv_auroc": round(float(roc_auc_score(y_co, [c["p_ch2_s42"] for c in sub])) * 100.0, 2) if len(np.unique(y_co)) == 2 else None,
                "g2_lynx_auroc": round(float(roc_auc_score(y_co, [c["p_lynx"] for c in sub])) * 100.0, 2) if len(np.unique(y_co)) == 2 else None,
                "g2_len_auroc": round(float(roc_auc_score(y_co, [c["p_corr_len"] for c in sub])) * 100.0, 2) if len(np.unique(y_co)) == 2 else None,
            }

        # 4b. Gate-2 accuracy, precision, AUROC, Brier, ECE restricted strictly to Gate-1-triggered subset
        g1_triggered = []
        for t in trs:
            g1_triggered.extend(get_candidate_checkpoints(t, "dualgate", tau1=0.70, w=2))
        y_trig = np.array([int(c["y_ckpt_corr"]) for c in g1_triggered], dtype=np.int64)
        p_trig = np.array([float(c["p_ch2_s42"]) for c in g1_triggered], dtype=np.float64)
        pred_stop = p_trig >= 0.85
        g1_subset_cal = {
            "n_triggered_ckpts": len(g1_triggered),
            "true_corr_rate_pct": round(float(y_trig.mean() * 100.0), 2) if len(y_trig) else None,
            "g2_auroc_pct": round(float(roc_auc_score(y_trig, p_trig) * 100.0), 2) if len(np.unique(y_trig)) == 2 else None,
            "g2_brier": round(float(brier_score_loss(y_trig, p_trig)), 4) if len(y_trig) else None,
            "g2_ece": compute_ece(y_trig, p_trig) if len(y_trig) else None,
            "stop_precision_at_0.85_pct": round(float(y_trig[pred_stop].mean() * 100.0), 2) if pred_stop.sum() > 0 else None,
            "n_pred_stop": int(pred_stop.sum()),
        }

        # 4c. Natural-Closed vs Budget-Truncated trace breakdown
        trunc_split = {}
        for label, mask_val in (("natural_closed", True), ("budget_truncated", False)):
            sub_trs = [t for t in trs if t["has_end_tag"] == mask_val]
            if not sub_trs:
                continue
            full_o = [{"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "early_stopped": 0} for t in sub_trs]
            otv_o = eval_with_decision_rule(sub_trs, "otv_every", "fixed")
            per_o = eval_with_decision_rule(sub_trs, "periodic", "fixed", sched_kwargs={"period": 1024})
            len_o = eval_with_decision_rule(sub_trs, "length_only", "fixed", sched_kwargs=cal_selected_call["Length_Only"]["skw"])
            dg_o = eval_with_decision_rule(sub_trs, "dualgate", "fixed", sched_kwargs={"tau1": 0.70, "w": 2})
            dg_tm = eval_with_decision_rule(sub_trs, "dualgate", "tm_conformal", sched_kwargs={"tau1": 0.70, "w": 2}, tm_quantile=tm_cals["DualGate"]["single_rollout"]["a0.15"]["quantile"])
            trunc_split[label] = {
                "n_traces": len(sub_trs),
                "Full": summarize_outcomes(sub_trs, full_o, n_boot=2000, seed=42),
                "OTV_Every": summarize_outcomes(sub_trs, otv_o, n_boot=2000, seed=42),
                "Periodic_1024": summarize_outcomes(sub_trs, per_o, n_boot=2000, seed=42),
                "Length_Only": summarize_outcomes(sub_trs, len_o, n_boot=2000, seed=42),
                "DualGate_Fixed": summarize_outcomes(sub_trs, dg_o, n_boot=2000, seed=42),
                "DualGate_TM15": summarize_outcomes(sub_trs, dg_tm, n_boot=2000, seed=42),
            }

        p12_analysis[sp] = {
            "position_stratified_auroc": strat,
            "gate1_selected_subset_calibration": g1_subset_cal,
            "truncation_breakdown": trunc_split,
        }

    print("\n=== MODULE 4 (P1-2) POSITION-STRATIFIED AUROC & TRUNCATION ===", flush=True)
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        print(f"--- {sp} | G1-selected Gate2 cal: {p12_analysis[sp]['gate1_selected_subset_calibration']} ---", flush=True)
        for bk, v in p12_analysis[sp]["position_stratified_auroc"].items():
            print(f"  pos={bk:9s} (n={v['n']:4d}) | G1 PlanC={v['g1_planC_auroc']} vs Len={v['g1_len_auroc']} | G2 KV={v['g2_kv_auroc']} vs LYNX={v['g2_lynx_auroc']} vs Len={v['g2_len_auroc']}", flush=True)
        for tlab, td in p12_analysis[sp]["truncation_breakdown"].items():
            print(
                f"  [{tlab:16s}, n={td['n_traces']:3d}] Full={td['Full']['acc_pct']}% | DG_Fix={td['DualGate_Fixed']['acc_pct']}% (-{td['DualGate_Fixed']['save_pct']}%, {td['DualGate_Fixed']['mean_calls']}c) | Per1024={td['Periodic_1024']['acc_pct']}% (-{td['Periodic_1024']['save_pct']}%, {td['Periodic_1024']['mean_calls']}c) | LenOnly={td['Length_Only']['acc_pct']}% (-{td['Length_Only']['save_pct']}%, {td['Length_Only']['mean_calls']}c)",
                flush=True,
            )

    summary = {
        "feature_count_plan_c": len(plan_c_cols),
        "feature_names_plan_c": plan_c_cols,
        "split_accounting": split_accounting,
        "p01_diagnostics": p01_diagnostics,
        "p01_tm_calibrations": tm_cals,
        "p01_attribution": p01_attribution,
        "p02_matched_schedulers": p02_matched,
        "p02_tm_conformal_schedulers": p02_tm_comparison,
        "p04_uada_audit": p04_uada,
        "p12_length_and_truncation": p12_analysis,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSAVED FULL V4 RIGOR AUDIT -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
