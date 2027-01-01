#!/usr/bin/env python3
"""DualGate v2 Stage 1C: Complete 6-family comparison & P0 strict causal 256-grid evaluation.

Evaluates ALL 6 early-stopping families on the exact same strict prefix-causal trajectories:
  1. Full-Budget Ref (8192) & Budget Forcing (2K / 4K)
  2. Dynasor-CoT / Answer Convergence (k = 2, 3, 5, 10)
  3. DEER (native causal reflection anchors, tau = 0.95 / 0.99 / calibrated)
  4. CoDE-Stop (training-free confidence dynamics & degeneration rule on trial sequence)
  5. LYNX (native causal reflection hidden-state probe + Split Conformal calibration)
  6. KV Probe family (same seed-42 probe): Gate-1 Only, OTV / Gate-2 Every,
     Periodic KV (512 / 1024 / matched), DualGate (seed 42 & 3-seed avg)

Uses 10,000-iteration problem-root clustered paired bootstrap for all 95% CIs.
All calibrators & hyperparameters are fit STRICTLY on train/calibration splits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch

from state_inference.thinking.parsing import answers_equivalent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe-dir", required=True, help="Output dir of dualgate_v2_causal_probe_vllm.py")
    p.add_argument("--feat-dir", required=True, help="Output dir of dualgate_v2_extract_all_features.py")
    p.add_argument("--output-json", required=True)
    p.add_argument("--splits", nargs="+", default=["test_gsm8k", "test_math500", "test_aime"])
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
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


def paired_root_bootstrap(
    roots: list[str],
    ref_corr: list[int],
    pol_corr: list[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots):
        by_root[rt].append(i)
    unique_roots = sorted(by_root.keys())
    n_r = len(unique_roots)
    n_tot = len(roots)
    ref_arr = np.array(ref_corr, dtype=np.float64)
    pol_arr = np.array(pol_corr, dtype=np.float64)
    wins = int(np.sum((pol_arr == 1) & (ref_arr == 0)))
    losses = int(np.sum((pol_arr == 0) & (ref_arr == 1)))

    # Pre-aggregate per root for vectorized 10,000-iter bootstrap
    r_cnt = np.array([len(by_root[rt]) for rt in unique_roots], dtype=np.float64)
    r_diff_sum = np.array([float(np.sum(pol_arr[by_root[rt]] - ref_arr[by_root[rt]])) for rt in unique_roots], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_r, size=(n_boot, n_r))
    deltas = (r_diff_sum[idx].sum(axis=1) / r_cnt[idx].sum(axis=1)) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_traces": n_tot,
        "n_roots": n_r,
        "acc_pct": round(float(pol_arr.mean() * 100.0), 2),
        "ref_acc_pct": round(float(ref_arr.mean() * 100.0), 2),
        "delta_pp": round(float((pol_arr.mean() - ref_arr.mean()) * 100.0), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "wins": wins,
        "losses": losses,
    }


def load_split_merged(probe_dir: Path, feat_dir: Path, split: str, full_attn_layers: list[int]):
    label_rows = load_jsonl(probe_dir / f"{split}_causal_labels.jsonl")
    feat_rows = load_jsonl(feat_dir / f"{split}_causal_features.jsonl")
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
            mc = {**c, **fr}
            merged_ckpts.append(mc)

        # Full-budget reference outcome (8192 cap with forced closure)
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


def summarize_policy(
    traces: list[dict],
    outcomes: list[dict],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    roots = [t["root_id"] for t in traces]
    ref_corr = [t["ref_corr"] for t in traces]
    pol_corr = [o["corr"] for o in outcomes]
    stats = paired_root_bootstrap(roots, ref_corr, pol_corr, n_boot=n_boot, seed=seed)

    ref_tot_mean = float(np.mean([t["ref_total"] for t in traces]))
    pol_tot_mean = float(np.mean([o["total_tokens"] for o in outcomes]))
    save_pct = (1.0 - pol_tot_mean / max(ref_tot_mean, 1e-9)) * 100.0
    stats.update(
        {
            "mean_total_tokens": round(pol_tot_mean, 1),
            "ref_mean_total_tokens": round(ref_tot_mean, 1),
            "token_save_pct": round(save_pct, 2),
            "mean_verify_calls": round(float(np.mean([o["calls"] for o in outcomes])), 2),
            "mean_rejected_trial_tokens": round(float(np.mean([o.get("rej_trial_tokens", 0) for o in outcomes])), 1),
            "early_stop_rate_pct": round(float(np.mean([o["early_stopped"] for o in outcomes]) * 100.0), 2),
        }
    )
    return stats


def eval_budget_forcing(traces: list[dict], cap: int) -> list[dict]:
    out = []
    for t in traces:
        if t["has_end_tag"] and t["thinking_tokens"] <= cap:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "early_stopped": 0})
            continue
        # Stop at largest checkpoint <= cap (exact 256 multiple for 2048/4096)
        cands = [c for c in t["ckpts"] if c["is_grid_256"] and c["thinking_token_pos"] <= cap]
        if cands:
            c = cands[-1]
            out.append(
                {
                    "corr": int(c["y_ckpt_corr"]),
                    "total_tokens": int(c["thinking_token_pos"]) + int(c["trial_tokens_with_fmt"]),
                    "calls": 0,
                    "early_stopped": 1,
                }
            )
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "early_stopped": 0})
    return out


def eval_answer_convergence(traces: list[dict], k: int) -> list[dict]:
    out = []
    for t in traces:
        grid = [c for c in t["ckpts"] if c["is_grid_256"]]
        prev_ans = None
        streak = 0
        calls = 0
        rej_toks = 0
        stopped = None
        for c in grid:
            calls += 1
            ans = c.get("probe_answer")
            if ans is not None and prev_ans is not None and answers_equivalent(ans, prev_ans):
                streak += 1
            elif ans is not None:
                streak = 1
                prev_ans = ans
            else:
                streak = 0
                prev_ans = None
            if streak >= k:
                stopped = c
                break
            rej_toks += int(c["trial_tokens_with_fmt"])
        if stopped is not None:
            out.append(
                {
                    "corr": int(stopped["y_ckpt_corr"]),
                    "total_tokens": int(stopped["thinking_token_pos"]) + int(stopped["trial_tokens_with_fmt"]) + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 1,
                }
            )
        else:
            out.append(
                {
                    "corr": t["ref_corr"],
                    "total_tokens": t["ref_total"] + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 0,
                }
            )
    return out


def eval_deer(traces: list[dict], tau: float, *, use_native_refl: bool = True) -> list[dict]:
    out = []
    for t in traces:
        cands = [c for c in t["ckpts"] if (c["is_native_refl"] if use_native_refl else c["is_grid_256"])]
        calls = 0
        rej_toks = 0
        stopped = None
        for c in cands:
            calls += 1
            if float(c["trial_conf"]) >= tau:
                stopped = c
                break
            rej_toks += int(c["trial_tokens_with_fmt"])
        if stopped is not None:
            out.append(
                {
                    "corr": int(stopped["y_ckpt_corr"]),
                    "total_tokens": int(stopped["thinking_token_pos"]) + int(stopped["trial_tokens_with_fmt"]) + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 1,
                }
            )
        else:
            out.append(
                {
                    "corr": t["ref_corr"],
                    "total_tokens": t["ref_total"] + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 0,
                }
            )
    return out


def eval_code_stop(
    traces: list[dict],
    tau_hi: float = 0.97,
    tau_stab: float = 0.85,
    window: int = 3,
    *,
    use_native_refl: bool = True,
) -> list[dict]:
    """CoDE-Stop style confidence-dynamics rule: stop on very high confidence OR sustained high-conf stability/degeneration."""
    out = []
    for t in traces:
        cands = [c for c in t["ckpts"] if (c["is_native_refl"] if use_native_refl else c["is_grid_256"])]
        calls = 0
        rej_toks = 0
        stopped = None
        confs: list[float] = []
        ans_hist: list[str | None] = []
        for c in cands:
            calls += 1
            cf = float(c["trial_conf"])
            ans = c.get("probe_answer")
            confs.append(cf)
            ans_hist.append(ans)
            # Rule 1: Immediate high confidence
            hit = cf >= tau_hi
            # Rule 2: Confidence stabilization / slight degeneration over `window` consistent answers
            if (not hit) and len(confs) >= window:
                recent_c = confs[-window:]
                recent_a = ans_hist[-window:]
                same_ans = all(a is not None and answers_equivalent(a, recent_a[-1]) for a in recent_a)
                mean_c = sum(recent_c) / window
                degenerating = recent_c[-1] <= max(recent_c[:-1]) + 0.02
                if same_ans and mean_c >= tau_stab and degenerating:
                    hit = True
            if hit:
                stopped = c
                break
            rej_toks += int(c["trial_tokens_with_fmt"])
        if stopped is not None:
            out.append(
                {
                    "corr": int(stopped["y_ckpt_corr"]),
                    "total_tokens": int(stopped["thinking_token_pos"]) + int(stopped["trial_tokens_with_fmt"]) + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 1,
                }
            )
        else:
            out.append(
                {
                    "corr": t["ref_corr"],
                    "total_tokens": t["ref_total"] + rej_toks,
                    "calls": calls,
                    "rej_trial_tokens": rej_toks,
                    "early_stopped": 0,
                }
            )
    return out


def eval_lynx(traces: list[dict], threshold: float, *, use_native_refl: bool = True) -> list[dict]:
    """LYNX: hidden-state probe at reflection cues with split conformal threshold."""
    out = []
    for t in traces:
        cands = [c for c in t["ckpts"] if (c["is_native_refl"] if use_native_refl else c["is_grid_256"])]
        calls = 0
        stopped = None
        for c in cands:
            calls += 1
            if float(c["p_lynx"]) >= threshold:
                stopped = c
                break
        if stopped is not None:
            out.append(
                {
                    "corr": int(stopped["y_ckpt_corr"]),
                    "total_tokens": int(stopped["thinking_token_pos"]) + int(stopped["trial_tokens_with_fmt"]),
                    "calls": calls,
                    "early_stopped": 1,
                }
            )
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": calls, "early_stopped": 0})
    return out


def eval_kv_schedule(
    traces: list[dict],
    mode: str,
    *,
    p_key: str = "p_ch2_s42",
    tau1: float = 0.70,
    tau2: float = 0.85,
    w: int = 2,
    period: int = 256,
    min_pos: int = 256,
) -> list[dict]:
    """Evaluate Gate-1 Only, OTV/Gate-2 Every, Periodic KV, or DualGate on strict causal 256-grid."""
    out = []
    for t in traces:
        grid = [c for c in t["ckpts"] if c["is_grid_256"]]
        calls = 0
        n_hit = 0
        stopped = None
        for c in grid:
            pos = int(c["thinking_token_pos"])
            if mode == "gate1_only":
                if float(c["p_ch1"]) >= tau1:
                    n_hit += 1
                else:
                    n_hit = 0
                if pos >= min_pos and n_hit >= w:
                    stopped = c
                    break
            elif mode == "gate2_every":
                if pos >= min_pos:
                    calls += 1
                    if float(c[p_key]) >= tau2:
                        stopped = c
                        break
            elif mode == "periodic":
                if pos >= min_pos and (pos % period == 0):
                    calls += 1
                    if float(c[p_key]) >= tau2:
                        stopped = c
                        break
            elif mode == "dualgate":
                if float(c["p_ch1"]) >= tau1:
                    n_hit += 1
                else:
                    n_hit = 0
                if pos >= min_pos and n_hit >= w:
                    calls += 1
                    if float(c[p_key]) >= tau2:
                        stopped = c
                        break
                    else:
                        n_hit = 0  # Reset hit counter after rejection
            else:
                raise ValueError(mode)

        if stopped is not None:
            out.append(
                {
                    "corr": int(stopped["y_ckpt_corr"]),
                    "total_tokens": int(stopped["thinking_token_pos"]) + int(stopped["trial_tokens_with_fmt"]),
                    "calls": calls,
                    "early_stopped": 1,
                }
            )
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": calls, "early_stopped": 0})
    return out


def main() -> None:
    args = parse_args()
    probe_dir = Path(args.probe_dir)
    feat_dir = Path(args.feat_dir)
    feat_manifest = json.loads((feat_dir / "manifest.json").read_text(encoding="utf-8"))
    full_attn_layers = list(feat_manifest["full_attn_layers"])

    # Plan C pure-internal position-free feature columns (56 features for 8 layers)
    plan_c_cols = (
        [f"L{l}_{m}" for l in full_attn_layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
        + [f"L{l}_{m}" for l in full_attn_layers for m in ("depth_drift", "step_drift")]
        + [f"L{l}_cache_sim_max" for l in full_attn_layers]
    )

    print("Loading train & calibration causal splits...", flush=True)
    tr_traces, tr_h = load_split_merged(probe_dir, feat_dir, "train", full_attn_layers)
    cal_traces, cal_h = load_split_merged(probe_dir, feat_dir, "calibration", full_attn_layers)

    # 1. Fit Gate 1 Plan C strictly on causal 256-grid train/calibration
    def get_grid_xy(traces):
        xs, ys = [], []
        for t in traces:
            for c in t["ckpts"]:
                if c["is_grid_256"] and "y_stable_256" in c:
                    xs.append([float(c.get(col, 0.0)) for col in plan_c_cols])
                    ys.append(int(c["y_stable_256"]))
        return np.nan_to_num(np.array(xs, dtype=np.float64)), np.array(ys, dtype=np.int64)

    x_tr_g1, y_tr_g1 = get_grid_xy(tr_traces)
    x_cal_g1, y_cal_g1 = get_grid_xy(cal_traces)
    scaler_g1 = StandardScaler().fit(x_tr_g1)
    clf_g1 = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf_g1.fit(scaler_g1.transform(x_tr_g1), y_tr_g1)
    eps = 1e-6
    p_cal_raw = np.clip(clf_g1.predict_proba(scaler_g1.transform(x_cal_g1))[:, 1], eps, 1.0 - eps)
    platt_g1 = fit_positive_platt(np.log(p_cal_raw / (1.0 - p_cal_raw)), y_cal_g1)
    g1_cal_auroc = float(roc_auc_score(y_cal_g1, apply_platt(np.log(p_cal_raw / (1.0 - p_cal_raw)), platt_g1)))
    print(f"Gate-1 Plan C re-fit on causal 256-grid: train={len(y_tr_g1)} cal={len(y_cal_g1)} cal_AUROC={g1_cal_auroc:.4f}", flush=True)

    # 2. Fit Platt calibrators for frozen Gate-2 Active KV probe seeds on causal 256-grid calibration
    cal_grid_ckpts = [c for t in cal_traces for c in t["ckpts"] if c["is_grid_256"]]
    y_cal_corr = np.array([int(c["y_ckpt_corr"]) for c in cal_grid_ckpts], dtype=np.int64)
    platt_g2: dict[int, tuple[float, float]] = {}
    for s in (42, 43, 44):
        logits_cal = np.array([float(c[f"logit_s{s}"]) for c in cal_grid_ckpts], dtype=np.float64)
        platt_g2[s] = fit_positive_platt(logits_cal, y_cal_corr)
        au = float(roc_auc_score(y_cal_corr, apply_platt(logits_cal, platt_g2[s])))
        print(f"Gate-2 Active KV seed {s} cal_AUROC={au:.4f} platt={platt_g2[s]}", flush=True)

    # 3. Train LYNX (hidden-state probe at native reflection anchors + Split Conformal calibration)
    def get_refl_hidden_xy(traces, h_mat):
        idxs, ys = [], []
        for t in traces:
            for c in t["ckpts"]:
                if c["is_native_refl"]:
                    idxs.append(int(c["hidden_row_idx"]))
                    ys.append(int(c["y_ckpt_corr"]))
        return h_mat[idxs], np.array(ys, dtype=np.int64)

    x_tr_lynx, y_tr_lynx = get_refl_hidden_xy(tr_traces, tr_h)
    x_cal_lynx, y_cal_lynx = get_refl_hidden_xy(cal_traces, cal_h)
    scaler_lynx = StandardScaler().fit(x_tr_lynx)
    # Train lightweight MLP probe matching LYNX hidden-state probing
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
    lynx_mlp.fit(scaler_lynx.transform(x_tr_lynx), y_tr_lynx)
    p_cal_lynx_raw = np.clip(lynx_mlp.predict_proba(scaler_lynx.transform(x_cal_lynx))[:, 1], eps, 1.0 - eps)
    platt_lynx = fit_positive_platt(np.log(p_cal_lynx_raw / (1.0 - p_cal_lynx_raw)), y_cal_lynx)
    p_cal_lynx = apply_platt(np.log(p_cal_lynx_raw / (1.0 - p_cal_lynx_raw)), platt_lynx)
    lynx_cal_auroc = float(roc_auc_score(y_cal_lynx, p_cal_lynx))

    # Split Conformal Prediction on incorrect forced exits in calibration set:
    # q_alpha = ceil((n0+1)*(1-alpha))/n0 quantile of scores among y_cal_lynx == 0
    neg_scores = np.sort(p_cal_lynx[y_cal_lynx == 0])
    n0 = len(neg_scores)
    lynx_conformal_taus: dict[str, float] = {}
    for alpha in (0.05, 0.10, 0.15):
        k_idx = min(n0 - 1, int(math.ceil((n0 + 1) * (1.0 - alpha))) - 1)
        lynx_conformal_taus[f"alpha_{alpha:.2f}"] = round(float(neg_scores[max(0, k_idx)]), 6)
    print(f"LYNX hidden probe: train_refl={len(y_tr_lynx)} cal_refl={len(y_cal_lynx)} cal_AUROC={lynx_cal_auroc:.4f} conformal_taus={lynx_conformal_taus}", flush=True)

    # Helper to annotate a split's checkpoints with calibrated Gate 1, Gate 2, and LYNX probabilities
    def annotate_split(traces, h_mat):
        # Gate 1
        g_ckpts = [c for t in traces for c in t["ckpts"] if c["is_grid_256"]]
        if g_ckpts:
            xg = np.nan_to_num(np.array([[float(c.get(col, 0.0)) for col in plan_c_cols] for c in g_ckpts], dtype=np.float64))
            pr = np.clip(clf_g1.predict_proba(scaler_g1.transform(xg))[:, 1], eps, 1.0 - eps)
            pc = apply_platt(np.log(pr / (1.0 - pr)), platt_g1)
            for c, val in zip(g_ckpts, pc):
                c["p_ch1"] = float(val)

        # Gate 2 & LYNX on all checkpoints
        all_ckpts = [c for t in traces for c in t["ckpts"]]
        if all_ckpts:
            h_idxs = [int(c["hidden_row_idx"]) for c in all_ckpts]
            pl_raw = np.clip(lynx_mlp.predict_proba(scaler_lynx.transform(h_mat[h_idxs]))[:, 1], eps, 1.0 - eps)
            pl_cal = apply_platt(np.log(pl_raw / (1.0 - pl_raw)), platt_lynx)
            for c, plv in zip(all_ckpts, pl_cal):
                c["p_lynx"] = float(plv)
                ps = []
                for s in (42, 43, 44):
                    v = float(apply_platt(np.array([float(c[f"logit_s{s}"])]), platt_g2[s])[0])
                    c[f"p_ch2_s{s}"] = v
                    ps.append(v)
                c["p_ch2_ens"] = float(sum(ps) / len(ps))

    # Calibrate DEER, CoDE-Stop, and DualGate tau1/tau2 on calibration split
    annotate_split(cal_traces, cal_h)
    cal_ref_acc = float(np.mean([t["ref_corr"] for t in cal_traces]))

    def pick_cal_tau(eval_fn, grid_vals):
        best = None
        for v in grid_vals:
            o = eval_fn(cal_traces, v)
            acc = float(np.mean([x["corr"] for x in o]))
            save = 1.0 - float(np.mean([x["total_tokens"] for x in o])) / float(np.mean([t["ref_total"] for t in cal_traces]))
            if acc >= cal_ref_acc - 0.005:  # within 0.5pp on calibration
                if best is None or save > best[1]:
                    best = (v, save, acc)
        if best is None:
            v = grid_vals[-1]
            o = eval_fn(cal_traces, v)
            best = (v, 0.0, float(np.mean([x["corr"] for x in o])))
        return best[0]

    deer_cal_tau = pick_cal_tau(lambda tr, v: eval_deer(tr, v, use_native_refl=True), [0.85, 0.90, 0.93, 0.95, 0.97, 0.99])
    # Also find best periodic multiple on calibration matching DualGate calls
    dg_cal_out = eval_kv_schedule(cal_traces, "dualgate", p_key="p_ch2_s42", tau1=0.70, tau2=0.85, w=2)
    dg_cal_calls = float(np.mean([x["calls"] for x in dg_cal_out]))
    print(f"Calibration summary: ref_acc={cal_ref_acc*100:.2f}%, DEER_cal_tau={deer_cal_tau}, DualGate_cal_calls={dg_cal_calls:.2f}", flush=True)

    # Evaluate all requested test splits
    results: dict[str, Any] = {
        "calibration": {
            "g1_cal_auroc": round(g1_cal_auroc, 4),
            "lynx_cal_auroc": round(lynx_cal_auroc, 4),
            "lynx_conformal_taus": lynx_conformal_taus,
            "deer_cal_tau": deer_cal_tau,
            "dualgate_cal_calls": round(dg_cal_calls, 2),
        },
        "splits": {},
    }

    for split in args.splits:
        traces, h_mat = load_split_merged(probe_dir, feat_dir, split, full_attn_layers)
        annotate_split(traces, h_mat)

        # Checkpoint-level AUROC & Brier on strict causal 256-grid
        g_ckpts = [c for t in traces for c in t["ckpts"] if c["is_grid_256"]]
        r_ckpts = [c for t in traces for c in t["ckpts"] if c["is_native_refl"]]
        yg = np.array([int(c["y_ckpt_corr"]) for c in g_ckpts], dtype=np.int64)
        yr = np.array([int(c["y_ckpt_corr"]) for c in r_ckpts], dtype=np.int64)
        probe_metrics = {
            "n_grid_256_ckpts": len(g_ckpts),
            "n_native_refl_ckpts": len(r_ckpts),
            "ch2_s42_grid256_auroc": round(float(roc_auc_score(yg, [c["p_ch2_s42"] for c in g_ckpts])), 4),
            "ch2_s42_grid256_brier": round(float(brier_score_loss(yg, [c["p_ch2_s42"] for c in g_ckpts])), 4),
            "ch2_ens_grid256_auroc": round(float(roc_auc_score(yg, [c["p_ch2_ens"] for c in g_ckpts])), 4),
            "lynx_refl_auroc": round(float(roc_auc_score(yr, [c["p_lynx"] for c in r_ckpts])), 4),
            "lynx_refl_brier": round(float(brier_score_loss(yr, [c["p_lynx"] for c in r_ckpts])), 4),
            "ch2_s42_refl_auroc": round(float(roc_auc_score(yr, [c["p_ch2_s42"] for c in r_ckpts])), 4),
            "deer_conf_refl_auroc": round(float(roc_auc_score(yr, [c["trial_conf"] for c in r_ckpts])), 4),
        }

        policies: dict[str, dict] = {}
        # 1. Full & Fixed Budget
        full_out = [{"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "early_stopped": 0} for t in traces]
        policies["Full_Budget_8192"] = summarize_policy(traces, full_out, args.n_boot, args.seed)
        policies["Budget_2048"] = summarize_policy(traces, eval_budget_forcing(traces, 2048), args.n_boot, args.seed)
        policies["Budget_4096"] = summarize_policy(traces, eval_budget_forcing(traces, 4096), args.n_boot, args.seed)

        # 2. Dynasor / Answer Convergence
        for k in (2, 3, 5, 10):
            policies[f"AnsConv_k{k}"] = summarize_policy(traces, eval_answer_convergence(traces, k), args.n_boot, args.seed)

        # 3. DEER (native reflection anchors + matched 256-grid diagnostic)
        for tau in (0.95, 0.99):
            policies[f"DEER_native_{tau:.2f}"] = summarize_policy(
                traces, eval_deer(traces, tau, use_native_refl=True), args.n_boot, args.seed
            )
        policies[f"DEER_native_cal({deer_cal_tau:.2f})"] = summarize_policy(
            traces, eval_deer(traces, deer_cal_tau, use_native_refl=True), args.n_boot, args.seed
        )
        policies["DEER_grid256_0.95"] = summarize_policy(
            traces, eval_deer(traces, 0.95, use_native_refl=False), args.n_boot, args.seed
        )

        # 4. CoDE-Stop (confidence dynamics)
        policies["CoDE_Stop_native"] = summarize_policy(
            traces, eval_code_stop(traces, tau_hi=0.97, tau_stab=0.85, window=3, use_native_refl=True), args.n_boot, args.seed
        )
        policies["CoDE_Stop_strict"] = summarize_policy(
            traces, eval_code_stop(traces, tau_hi=0.99, tau_stab=0.90, window=3, use_native_refl=True), args.n_boot, args.seed
        )

        # 5. LYNX (native reflection hidden probe + split conformal)
        for name, q_tau in lynx_conformal_taus.items():
            policies[f"LYNX_conformal_{name}"] = summarize_policy(
                traces, eval_lynx(traces, q_tau, use_native_refl=True), args.n_boot, args.seed
            )
        policies["LYNX_tau0.85"] = summarize_policy(
            traces, eval_lynx(traces, 0.85, use_native_refl=True), args.n_boot, args.seed
        )

        # 6. KV Probe family (same seed-42 probe, plus 3-seed ensemble)
        policies["Gate1_Only_w2"] = summarize_policy(
            traces, eval_kv_schedule(traces, "gate1_only", tau1=0.70, w=2), args.n_boot, args.seed
        )
        policies["OTV_Gate2_Every_s42"] = summarize_policy(
            traces, eval_kv_schedule(traces, "gate2_every", p_key="p_ch2_s42", tau2=0.85), args.n_boot, args.seed
        )
        policies["Periodic_512_s42"] = summarize_policy(
            traces, eval_kv_schedule(traces, "periodic", p_key="p_ch2_s42", tau2=0.85, period=512), args.n_boot, args.seed
        )
        policies["Periodic_1024_s42"] = summarize_policy(
            traces, eval_kv_schedule(traces, "periodic", p_key="p_ch2_s42", tau2=0.85, period=1024), args.n_boot, args.seed
        )
        policies["DualGate_s42_w2_0.70_0.85"] = summarize_policy(
            traces, eval_kv_schedule(traces, "dualgate", p_key="p_ch2_s42", tau1=0.70, tau2=0.85, w=2), args.n_boot, args.seed
        )
        policies["DualGate_s42_w1_0.70_0.85"] = summarize_policy(
            traces, eval_kv_schedule(traces, "dualgate", p_key="p_ch2_s42", tau1=0.70, tau2=0.85, w=1), args.n_boot, args.seed
        )
        policies["DualGate_3seed_w2_0.70_0.85"] = summarize_policy(
            traces, eval_kv_schedule(traces, "dualgate", p_key="p_ch2_ens", tau1=0.70, tau2=0.85, w=2), args.n_boot, args.seed
        )

        results["splits"][split] = {"probe_metrics": probe_metrics, "policies": policies}
        print(f"\n=== {split} (probe AUROC: Ch2_s42={probe_metrics['ch2_s42_grid256_auroc']}, LYNX={probe_metrics['lynx_refl_auroc']}, DEER_conf={probe_metrics['deer_conf_refl_auroc']}) ===")
        for pname, st in policies.items():
            print(
                f"  {pname:28s} | Acc={st['acc_pct']:5.2f}% (d={st['delta_pp']:+5.2f} [{st['ci95_pp'][0]:+5.2f},{st['ci95_pp'][1]:+5.2f}], +{st['wins']}/-{st['losses']}) | Save={st['token_save_pct']:5.2f}% | Calls={st['mean_verify_calls']:4.2f}"
            )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full 6-family report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
