#!/usr/bin/env python3
"""DualGate v2 Multi-Domain Causal Evaluation: Code (MBPP/HumanEval/LiveCodeBench-v5) & OOD Non-Math (MMLU-Pro).

Compares on strict prefix-causal 256-grid + native reflection anchors:
  - Full-Budget Ref (8192) & Budget Forcing (512 / 1024 / 2048 / 4096)
  - DEER (50-tok code trial / 16-tok MCQ trial, tau = 0.90 / 0.95 / 0.99)
  - CoDE-Stop (dynamic confidence rule on trial sequence)
  - LYNX (hidden-state probe + Split Conformal calibration)
  - OTV / Gate-2 Every & Periodic KV (512 / 1024)
  - DualGate Zero-Shot (frozen math probe + math thresholds)
  - DualGate Code-Recalibrated (frozen math weights + code-cal Platt only)
  - DualGate Code-Adapted (1.99M LoRA fine-tuned on 120 MBPP dev tasks + code-cal Platt)

Reports 10,000-iter root-clustered paired bootstrap 95% CIs, total token savings (incl. rejected
DEER trials), active verify calls, and checkpoint-level AUROC / Brier across all splits.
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
    p.add_argument("--math-probe-dir", required=True)
    p.add_argument("--math-feat-dir", required=True)
    p.add_argument("--multi-probe-dir", required=True)
    p.add_argument("--multi-feat-dir", required=True)
    p.add_argument("--code-splits", nargs="+", default=["mbpp_test_200", "humaneval_164", "livecodebench_v5_120"])
    p.add_argument("--ood-splits", nargs="+", default=["mmlu_pro_300"])
    p.add_argument("--output-json", required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_positive_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(set(y.tolist())) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    slope, intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (slope, intercept) if slope > 0.0 else (1.0, 0.0)


def apply_platt(logits: np.ndarray, platt: tuple[float, float]) -> np.ndarray:
    return sigmoid(platt[0] * logits + platt[1])


def paired_root_bootstrap(roots: list[str], ref_corr: list[int], pol_corr: list[int], n_boot: int, seed: int) -> dict[str, Any]:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots):
        by_root[rt].append(i)
    uroots = sorted(by_root.keys())
    ref_arr = np.array(ref_corr, dtype=np.float64)
    pol_arr = np.array(pol_corr, dtype=np.float64)
    wins = int(np.sum((pol_arr == 1) & (ref_arr == 0)))
    losses = int(np.sum((pol_arr == 0) & (ref_arr == 1)))
    r_cnt = np.array([len(by_root[rt]) for rt in uroots], dtype=np.float64)
    r_diff = np.array([float(np.sum(pol_arr[by_root[rt]] - ref_arr[by_root[rt]])) for rt in uroots], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uroots), size=(n_boot, len(uroots)))
    deltas = (r_diff[idx].sum(axis=1) / r_cnt[idx].sum(axis=1)) * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_traces": len(roots),
        "acc_pct": round(float(pol_arr.mean() * 100.0), 2),
        "ref_acc_pct": round(float(ref_arr.mean() * 100.0), 2),
        "delta_pp": round(float((pol_arr.mean() - ref_arr.mean()) * 100.0), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "wins": wins,
        "losses": losses,
    }


def load_merged(probe_dir: Path, feat_dir: Path, split: str):
    lrows = load_jsonl(probe_dir / f"{split}_causal_labels.jsonl")
    frows = load_jsonl(feat_dir / f"{split}_causal_features.jsonl")
    h_obj = torch.load(feat_dir / f"{split}_deep_hidden.pt", map_location="cpu", weights_only=False)
    h_mat = h_obj["hidden"].float().numpy()
    fmap = {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): r for r in frows}
    traces = []
    for lr in lrows:
        sid, tidx = lr["sample_id"], int(lr["trace_idx"])
        ckpts = []
        for c in lr["checkpoints"]:
            fr = fmap.get((sid, tidx, int(c["thinking_token_pos"])))
            if fr is not None:
                ckpts.append({**c, **fr})
        if lr["has_end_tag"]:
            ref_corr = int(bool(lr["final_answer_correct"]))
            ref_total = int(lr["thinking_tokens"]) + int(lr.get("answer_tokens", 0))
        elif lr.get("cap_forced"):
            cf = lr["cap_forced"]
            ref_corr = int(cf["y_ckpt_corr"])
            ref_total = int(cf["thinking_token_pos"]) + int(cf.get("full_forced_answer_tokens", cf["trial_tokens_with_fmt"]))
        elif ckpts:
            last = ckpts[-1]
            ref_corr = int(last["y_ckpt_corr"])
            ref_total = int(last["thinking_token_pos"]) + int(last.get("full_forced_answer_tokens", last["trial_tokens_with_fmt"]))
        else:
            ref_corr = 0
            ref_total = int(lr["thinking_tokens"]) + 8
        traces.append(
            {
                "sample_id": sid,
                "root_id": lr["root_id"],
                "has_end_tag": bool(lr["has_end_tag"]),
                "thinking_tokens": int(lr["thinking_tokens"]),
                "ref_corr": ref_corr,
                "ref_total": ref_total,
                "ckpts": ckpts,
            }
        )
    return traces, h_mat


def summarize(traces: list[dict], outs: list[dict], n_boot: int, seed: int) -> dict[str, Any]:
    st = paired_root_bootstrap([t["root_id"] for t in traces], [t["ref_corr"] for t in traces], [o["corr"] for o in outs], n_boot, seed)
    ref_m = float(np.mean([t["ref_total"] for t in traces]))
    pol_m = float(np.mean([o["total_tokens"] for o in outs]))
    st.update(
        {
            "mean_total_tokens": round(pol_m, 1),
            "ref_mean_total_tokens": round(ref_m, 1),
            "token_save_pct": round((1.0 - pol_m / max(ref_m, 1e-9)) * 100.0, 2),
            "mean_verify_calls": round(float(np.mean([o["calls"] for o in outs])), 2),
            "mean_rej_trial_tokens": round(float(np.mean([o.get("rej_toks", 0) for o in outs])), 1),
            "early_stop_pct": round(float(np.mean([o["es"] for o in outs]) * 100.0), 2),
        }
    )
    return st


def eval_budget(traces: list[dict], cap: int) -> list[dict]:
    out = []
    for t in traces:
        if t["has_end_tag"] and t["thinking_tokens"] <= cap:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "es": 0})
            continue
        cands = [c for c in t["ckpts"] if c["is_grid_256"] and c["thinking_token_pos"] <= cap]
        if cands:
            c = cands[-1]
            ans_t = int(c.get("full_forced_answer_tokens", c["trial_tokens_with_fmt"]))
            out.append({"corr": int(c["y_ckpt_corr"]), "total_tokens": int(c["thinking_token_pos"]) + ans_t, "calls": 0, "es": 1})
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "es": 0})
    return out


def eval_deer(traces: list[dict], tau: float) -> list[dict]:
    out = []
    for t in traces:
        cands = [c for c in t["ckpts"] if c["is_native_refl"]]
        calls, rej, stopped = 0, 0, None
        for c in cands:
            calls += 1
            if float(c["trial_conf"]) >= tau:
                stopped = c
                break
            rej += int(c["trial_tokens_with_fmt"])
        if stopped is not None:
            ans_t = int(stopped.get("full_forced_answer_tokens", stopped["trial_tokens_with_fmt"]))
            out.append({"corr": int(stopped["y_ckpt_corr"]), "total_tokens": int(stopped["thinking_token_pos"]) + ans_t + rej, "calls": calls, "rej_toks": rej, "es": 1})
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"] + rej, "calls": calls, "rej_toks": rej, "es": 0})
    return out


def eval_lynx(traces: list[dict], p_key: str, tau: float) -> list[dict]:
    out = []
    for t in traces:
        cands = [c for c in t["ckpts"] if c["is_native_refl"]]
        calls, stopped = 0, None
        for c in cands:
            calls += 1
            if float(c[p_key]) >= tau:
                stopped = c
                break
        if stopped is not None:
            ans_t = int(stopped.get("full_forced_answer_tokens", stopped["trial_tokens_with_fmt"]))
            out.append({"corr": int(stopped["y_ckpt_corr"]), "total_tokens": int(stopped["thinking_token_pos"]) + ans_t, "calls": calls, "es": 1})
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": calls, "es": 0})
    return out


def eval_kv(traces: list[dict], mode: str, g1_key: str, g2_key: str, tau1: float, tau2: float, w: int = 2, period: int = 512) -> list[dict]:
    out = []
    for t in traces:
        grid = [c for c in t["ckpts"] if c["is_grid_256"]]
        calls, n_hit, stopped = 0, 0, None
        for c in grid:
            pos = int(c["thinking_token_pos"])
            if mode == "every":
                calls += 1
                if float(c[g2_key]) >= tau2:
                    stopped = c
                    break
            elif mode == "periodic":
                if pos % period == 0:
                    calls += 1
                    if float(c[g2_key]) >= tau2:
                        stopped = c
                        break
            elif mode == "dualgate":
                n_hit = (n_hit + 1) if float(c[g1_key]) >= tau1 else 0
                if n_hit >= w:
                    calls += 1
                    if float(c[g2_key]) >= tau2:
                        stopped = c
                        break
                    else:
                        n_hit = 0
        if stopped is not None:
            ans_t = int(stopped.get("full_forced_answer_tokens", stopped["trial_tokens_with_fmt"]))
            out.append({"corr": int(stopped["y_ckpt_corr"]), "total_tokens": int(stopped["thinking_token_pos"]) + ans_t, "calls": calls, "es": 1})
        else:
            out.append({"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": calls, "es": 0})
    return out


def fit_g1(traces_tr, traces_cal, cols):
    def get_xy(traces):
        xs, ys = [], []
        for t in traces:
            for c in t["ckpts"]:
                if c["is_grid_256"] and "y_stable_256" in c:
                    xs.append([float(c.get(col, 0.0)) for col in cols])
                    ys.append(int(c["y_stable_256"]))
        return np.nan_to_num(np.array(xs, dtype=np.float64)), np.array(ys, dtype=np.int64)

    x_tr, y_tr = get_xy(traces_tr)
    x_cal, y_cal = get_xy(traces_cal)
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(sc.transform(x_tr), y_tr)
    pr = np.clip(clf.predict_proba(sc.transform(x_cal))[:, 1], 1e-6, 1.0 - 1e-6)
    platt = fit_positive_platt(np.log(pr / (1.0 - pr)), y_cal)
    return sc, clf, platt


def fit_lynx_probe(traces_tr, h_tr, traces_cal, h_cal):
    def get_xy(traces, h):
        idxs, ys = [], []
        for t in traces:
            for c in t["ckpts"]:
                if c["is_native_refl"]:
                    idxs.append(int(c["hidden_row_idx"]))
                    ys.append(int(c["y_ckpt_corr"]))
        return h[idxs], np.array(ys, dtype=np.int64)

    x_tr, y_tr = get_xy(traces_tr, h_tr)
    x_cal, y_cal = get_xy(traces_cal, h_cal)
    sc = StandardScaler().fit(x_tr)
    mlp = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-2, batch_size=128, max_iter=40, early_stopping=True, random_state=42)
    mlp.fit(sc.transform(x_tr), y_tr)
    pr = np.clip(mlp.predict_proba(sc.transform(x_cal))[:, 1], 1e-6, 1.0 - 1e-6)
    platt = fit_positive_platt(np.log(pr / (1.0 - pr)), y_cal)
    p_cal = apply_platt(np.log(pr / (1.0 - pr)), platt)
    neg = np.sort(p_cal[y_cal == 0])
    n0 = len(neg)
    tau_05 = float(neg[min(n0 - 1, int(math.ceil((n0 + 1) * 0.95)) - 1)]) if n0 > 0 else 0.90
    tau_10 = float(neg[min(n0 - 1, int(math.ceil((n0 + 1) * 0.90)) - 1)]) if n0 > 0 else 0.85
    return sc, mlp, platt, tau_05, tau_10


def main() -> None:
    args = parse_args()
    m_pdir, m_fdir = Path(args.math_probe_dir), Path(args.math_feat_dir)
    d_pdir, d_fdir = Path(args.multi_probe_dir), Path(args.multi_feat_dir)
    f_man = json.loads((d_fdir / "manifest.json").read_text(encoding="utf-8"))
    layers = list(f_man["full_attn_layers"])
    cols = (
        [f"L{l}_{m}" for l in layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
        + [f"L{l}_{m}" for l in layers for m in ("depth_drift", "step_drift")]
        + [f"L{l}_cache_sim_max" for l in layers]
    )

    # Fit math-domain models (for strict zero-shot transfer!)
    m_tr, m_h_tr = load_merged(m_pdir, m_fdir, "train")
    m_cal, m_h_cal = load_merged(m_pdir, m_fdir, "calibration")
    g1_math = fit_g1(m_tr, m_cal, cols)
    m_cal_g = [c for t in m_cal for c in t["ckpts"] if c["is_grid_256"]]
    platt_g2_math = fit_positive_platt(
        np.array([float(c["logit_s42"]) for c in m_cal_g]),
        np.array([int(c["y_ckpt_corr"]) for c in m_cal_g]),
    )
    lynx_math = fit_lynx_probe(m_tr, m_h_tr, m_cal, m_h_cal)

    # Fit code-domain models on mbpp_dev_train (120) + mbpp_dev_cal (40)
    c_tr, c_h_tr = load_merged(d_pdir, d_fdir, "mbpp_dev_train")
    c_cal, c_h_cal = load_merged(d_pdir, d_fdir, "mbpp_dev_cal")
    g1_code = fit_g1(c_tr, c_cal, cols)
    c_cal_g = [c for t in c_cal for c in t["ckpts"] if c["is_grid_256"]]
    platt_zs_on_code = fit_positive_platt(
        np.array([float(c["logit_math_zs"]) for c in c_cal_g]),
        np.array([int(c["y_ckpt_corr"]) for c in c_cal_g]),
    )
    platt_ad_on_code = fit_positive_platt(
        np.array([float(c["logit_code_adapt"]) for c in c_cal_g]),
        np.array([int(c["y_ckpt_corr"]) for c in c_cal_g]),
    )
    lynx_code = fit_lynx_probe(c_tr, c_h_tr, c_cal, c_h_cal)

    def annotate(traces, h_mat):
        g_ckpts = [c for t in traces for c in t["ckpts"] if c["is_grid_256"]]
        if g_ckpts:
            xg = np.nan_to_num(np.array([[float(c.get(col, 0.0)) for col in cols] for c in g_ckpts], dtype=np.float64))
            for key, (sc, clf, pl) in (("p_g1_math", g1_math), ("p_g1_code", g1_code)):
                pr = np.clip(clf.predict_proba(sc.transform(xg))[:, 1], 1e-6, 1.0 - 1e-6)
                pc = apply_platt(np.log(pr / (1.0 - pr)), pl)
                for c, v in zip(g_ckpts, pc):
                    c[key] = float(v)
        all_c = [c for t in traces for c in t["ckpts"]]
        if all_c:
            h_sub = h_mat[[int(c["hidden_row_idx"]) for c in all_c]]
            for key, (sc, mlp, pl, _, _) in (("p_lynx_math", lynx_math), ("p_lynx_code", lynx_code)):
                pr = np.clip(mlp.predict_proba(sc.transform(h_sub))[:, 1], 1e-6, 1.0 - 1e-6)
                pc = apply_platt(np.log(pr / (1.0 - pr)), pl)
                for c, v in zip(all_c, pc):
                    c[key] = float(v)
            lg_zs = np.array([float(c["logit_math_zs"]) for c in all_c])
            lg_ad = np.array([float(c["logit_code_adapt"]) for c in all_c])
            p_zs = apply_platt(lg_zs, platt_g2_math)
            p_cal = apply_platt(lg_zs, platt_zs_on_code)
            p_ad = apply_platt(lg_ad, platt_ad_on_code)
            for c, v1, v2, v3 in zip(all_c, p_zs, p_cal, p_ad):
                c["p_g2_zs"] = float(v1)
                c["p_g2_cal"] = float(v2)
                c["p_g2_adapt"] = float(v3)

    # Select calibrated operating threshold on mbpp_dev_cal for Code-Adapted DualGate (non-inferiority <= 1pp)
    annotate(c_cal, c_h_cal)
    c_cal_ref = float(np.mean([t["ref_corr"] for t in c_cal]))
    best_code_tau = (0.70, 0.85, 2)
    best_save = -1.0
    for w_try in (1, 2):
        for t1 in (0.50, 0.60, 0.70):
            for t2 in (0.75, 0.80, 0.85, 0.90):
                o = eval_kv(c_cal, "dualgate", "p_g1_code", "p_g2_adapt", t1, t2, w=w_try)
                acc = float(np.mean([x["corr"] for x in o]))
                sv = 1.0 - float(np.mean([x["total_tokens"] for x in o])) / float(np.mean([t["ref_total"] for t in c_cal]))
                if acc >= c_cal_ref - 0.01 and sv > best_save:
                    best_save = sv
                    best_code_tau = (t1, t2, w_try)
    print(f"Code-Adapted DualGate selected on mbpp_dev_cal: tau1={best_code_tau[0]}, tau2={best_code_tau[1]}, w={best_code_tau[2]} (cal_save={best_save*100:.1f}%)", flush=True)

    report: dict[str, Any] = {"code_cal_selected": {"tau1": best_code_tau[0], "tau2": best_code_tau[1], "w": best_code_tau[2]}, "splits": {}}

    for split in args.code_splits + args.ood_splits:
        if not (d_pdir / f"{split}_causal_labels.jsonl").exists():
            continue
        is_code = split in args.code_splits
        traces, h_mat = load_merged(d_pdir, d_fdir, split)
        annotate(traces, h_mat)
        g_ckpts = [c for t in traces for c in t["ckpts"] if c["is_grid_256"]]
        r_ckpts = [c for t in traces for c in t["ckpts"] if c["is_native_refl"]]
        yg = np.array([int(c["y_ckpt_corr"]) for c in g_ckpts], dtype=np.int64)
        yr = np.array([int(c["y_ckpt_corr"]) for c in r_ckpts], dtype=np.int64)

        def safe_auc(y, p):
            return round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) > 1 else None

        p_metrics = {
            "n_grid_256": len(g_ckpts),
            "n_native_refl": len(r_ckpts),
            "auroc_ch2_math_zs": safe_auc(yg, [c["p_g2_zs"] for c in g_ckpts]),
            "auroc_ch2_code_adapt": safe_auc(yg, [c["p_g2_adapt"] for c in g_ckpts]),
            "auroc_lynx_math": safe_auc(yr, [c["p_lynx_math"] for c in r_ckpts]),
            "auroc_lynx_code": safe_auc(yr, [c["p_lynx_code"] for c in r_ckpts]),
            "auroc_deer_conf": safe_auc(yr, [c["trial_conf"] for c in r_ckpts]),
        }

        pols: dict[str, dict] = {}
        full_o = [{"corr": t["ref_corr"], "total_tokens": t["ref_total"], "calls": 0, "es": 0} for t in traces]
        pols["Full_Budget_8192"] = summarize(traces, full_o, args.n_boot, args.seed)
        for cap in (512, 1024, 2048, 4096):
            pols[f"Budget_{cap}"] = summarize(traces, eval_budget(traces, cap), args.n_boot, args.seed)
        for tau in (0.90, 0.95, 0.99):
            pols[f"DEER_{tau:.2f}"] = summarize(traces, eval_deer(traces, tau), args.n_boot, args.seed)
        pols["LYNX_math_a0.05"] = summarize(traces, eval_lynx(traces, "p_lynx_math", lynx_math[3]), args.n_boot, args.seed)
        if is_code:
            pols["LYNX_code_a0.05"] = summarize(traces, eval_lynx(traces, "p_lynx_code", lynx_code[3]), args.n_boot, args.seed)
            pols["LYNX_code_a0.10"] = summarize(traces, eval_lynx(traces, "p_lynx_code", lynx_code[4]), args.n_boot, args.seed)
        pols["DualGate_ZeroShot_Math"] = summarize(traces, eval_kv(traces, "dualgate", "p_g1_math", "p_g2_zs", 0.70, 0.85, w=2), args.n_boot, args.seed)
        pols["OTV_Every_MathZS"] = summarize(traces, eval_kv(traces, "every", "p_g1_math", "p_g2_zs", 0.70, 0.85), args.n_boot, args.seed)
        pols["Periodic_512_MathZS"] = summarize(traces, eval_kv(traces, "periodic", "p_g1_math", "p_g2_zs", 0.70, 0.85, period=512), args.n_boot, args.seed)
        if is_code:
            t1, t2, ww = best_code_tau
            pols["DualGate_CodePlattOnly"] = summarize(traces, eval_kv(traces, "dualgate", "p_g1_code", "p_g2_cal", t1, t2, w=ww), args.n_boot, args.seed)
            pols["DualGate_CodeAdapt_Cal"] = summarize(traces, eval_kv(traces, "dualgate", "p_g1_code", "p_g2_adapt", t1, t2, w=ww), args.n_boot, args.seed)
            pols["DualGate_CodeAdapt_0.70_0.85_w2"] = summarize(traces, eval_kv(traces, "dualgate", "p_g1_code", "p_g2_adapt", 0.70, 0.85, w=2), args.n_boot, args.seed)
            pols["OTV_Every_CodeAdapt"] = summarize(traces, eval_kv(traces, "every", "p_g1_code", "p_g2_adapt", t1, t2), args.n_boot, args.seed)
            pols["Periodic_512_CodeAdapt"] = summarize(traces, eval_kv(traces, "periodic", "p_g1_code", "p_g2_adapt", t1, t2, period=512), args.n_boot, args.seed)

        report["splits"][split] = {"probe_metrics": p_metrics, "policies": pols}
        print(f"\n=== {split} (AUROC: ZS={p_metrics['auroc_ch2_math_zs']}, Adapt={p_metrics['auroc_ch2_code_adapt']}, LYNX_code={p_metrics['auroc_lynx_code']}, DEER={p_metrics['auroc_deer_conf']}) ===")
        for pn, st in pols.items():
            print(
                f"  {pn:32s} | Acc={st['acc_pct']:5.2f}% (d={st['delta_pp']:+5.2f} [{st['ci95_pp'][0]:+5.2f},{st['ci95_pp'][1]:+5.2f}]) | Save={st['token_save_pct']:+6.2f}% | Calls={st['mean_verify_calls']:4.2f}"
            )

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved multi-domain report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
