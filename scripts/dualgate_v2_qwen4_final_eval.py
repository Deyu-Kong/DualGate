#!/usr/bin/env python3
"""
DualGate v2 Cross-Scale Experiment (Qwen4-35B-A3B, 30 GDN + 10 QSA + PLE MoE):
Final Unified 6-Family Strict Prefix-Causal 10,000-Bootstrap Evaluation across ALL 4 Benchmarks
(GSM8K, MATH-500, AIME 24/25, LiveCodeBench-v5) + MATH-500 L1-L5 Elasticity.

Strict Zero-Leakage Protocol:
  - Base predictors fit strictly on `train_all` (zero overlap with all 4 test splits):
      * Channel-1 Plan-C Gate (70-dim across 10 QSA anchor layers L3..L39)
      * L39 Anchor Linear Readout (C=0.001 regularized)
      * 3-Seed MoE-Aware 10-Layer QSA Active KV Probe (qwen4-35b-a3b-features-ch2-v2)
      * LYNX Baseline (L39 MLP + Split Conformal)
  - 3-weight Channel-2 calibrated log-odds fusion [PlanC, L39, 10L-QSA-KV] + Platt scaling
    fit STRICTLY on `cal_all` (0 test data touched).
  - Evaluates all 6 early-stopping families with 10,000-iter root-clustered paired bootstrap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import dualgate_v2_qwen4_eval_all as ev

FULL_ATTN_LAYERS = ev.FULL_ATTN_LAYERS
PLAN_C_SUFFIXES = ev.PLAN_C_SUFFIXES


def main():
    probe_dir = REPO_ROOT / "results/runs/dualgate-v2/qwen4-35b-a3b-causal-probe"
    feat_dir = REPO_ROOT / "results/runs/dualgate-v2/qwen4-35b-a3b-features-ch2-v2"
    out_path = REPO_ROOT / "reports/dualgate-v2/qwen4_35b_a3b_final_6families_4datasets.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    feat_cols = [f"L{l}_{s}" for l in FULL_ATTN_LAYERS for s in PLAN_C_SUFFIXES]
    tr_traces, tr_h = ev.load_split_merged(probe_dir, feat_dir, "train_all")
    cal_traces, cal_h = ev.load_split_merged(probe_dir, feat_dir, "cal_all")

    # 1. Fit Channel-1 Plan-C Gate & L39 Linear Readout strictly on train_all
    X_tr_g, y_tr_g, X_tr_h_all, y_tr_all = [], [], [], []
    for t in tr_traces:
        for c in t["ckpts"]:
            X_tr_h_all.append(tr_h[int(c["hidden_row_idx"])])
            y_tr_all.append(int(c["y_ckpt_corr"]))
            if c.get("is_grid_256") and feat_cols[0] in c:
                X_tr_g.append([float(c[k]) for k in feat_cols])
                y_tr_g.append(int(c["y_ckpt_corr"]))

    g_sc = StandardScaler().fit(np.asarray(X_tr_g, np.float32))
    g_clf = LogisticRegression(C=0.05, max_iter=1000).fit(g_sc.transform(np.asarray(X_tr_g, np.float32)), np.asarray(y_tr_g))

    h_sc = StandardScaler().fit(np.asarray(X_tr_h_all, np.float32))
    h_clf = LogisticRegression(C=0.001, max_iter=500).fit(h_sc.transform(np.asarray(X_tr_h_all, np.float32)), np.asarray(y_tr_all))

    # LYNX baseline (standard MLP + Split Conformal on cal_all)
    ly_clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42, early_stopping=True).fit(
        h_sc.transform(np.asarray(X_tr_h_all, np.float32)), np.asarray(y_tr_all)
    )

    # 2. Calibrate Channel-2 3-weight log-odds fusion [PlanC, L39, 10L-QSA-KV] strictly on cal_all
    M_cal_s44, M_cal_ens, y_cal_g, cal_ly_p, cal_ly_y = [], [], [], [], []
    for t in cal_traces:
        for c in t["ckpts"]:
            hx = h_sc.transform(cal_h[int(c["hidden_row_idx"])].reshape(1, -1))
            cal_ly_p.append(float(ly_clf.predict_proba(hx)[0, 1]))
            cal_ly_y.append(int(c["y_ckpt_corr"]))
            if c.get("is_grid_256") and feat_cols[0] in c:
                gx = g_sc.transform(np.asarray([[float(c[k]) for k in feat_cols]], np.float32))
                lg_g = float(g_clf.decision_function(gx)[0])
                lg_h = float(h_clf.decision_function(hx)[0])
                lg_kv_s44 = float(c["logit_s44"])
                lg_kv_ens = (float(c["logit_s42"]) + float(c["logit_s43"]) + float(c["logit_s44"])) / 3.0
                M_cal_s44.append([lg_g, lg_h, lg_kv_s44])
                M_cal_ens.append([lg_g, lg_h, lg_kv_ens])
                y_cal_g.append(int(c["y_ckpt_corr"]))

    y_cal_arr = np.asarray(y_cal_g)
    M_s44 = np.asarray(M_cal_s44, np.float32)
    M_ens = np.asarray(M_cal_ens, np.float32)
    sc_m1 = StandardScaler().fit(M_s44)
    meta_1 = LogisticRegression(C=0.5, max_iter=500).fit(sc_m1.transform(M_s44), y_cal_arr)
    sc_m3 = StandardScaler().fit(M_ens)
    meta_3 = LogisticRegression(C=0.5, max_iter=500).fit(sc_m3.transform(M_ens), y_cal_arr)

    # Split conformal for LYNX
    neg_ly = np.asarray([p for p, y in zip(cal_ly_p, cal_ly_y) if y == 0])
    lynx_taus = {}
    for alpha in (0.05, 0.10, 0.15):
        q = min(1.0, math.ceil((len(neg_ly) + 1) * (1.0 - alpha)) / len(neg_ly))
        lynx_taus[f"alpha_{alpha:.2f}"] = round(float(np.quantile(neg_ly, q)), 6)

    cal_summary = {
        "train_all_grid_ckpts": len(y_tr_g),
        "cal_all_grid_ckpts": len(y_cal_g),
        "ch1_planc_cal_auroc": round(float(roc_auc_score(y_cal_arr, M_ens[:, 0])), 4),
        "l39_linear_cal_auroc": round(float(roc_auc_score(y_cal_arr, M_ens[:, 1])), 4),
        "ch2_kv_ens_cal_auroc": round(float(roc_auc_score(y_cal_arr, M_ens[:, 2])), 4),
        "ch2_fused_1seed_cal_auroc": round(float(roc_auc_score(y_cal_arr, meta_1.predict_proba(sc_m1.transform(M_s44))[:, 1])), 4),
        "ch2_fused_3seed_cal_auroc": round(float(roc_auc_score(y_cal_arr, meta_3.predict_proba(sc_m3.transform(M_ens))[:, 1])), 4),
        "meta_3seed_weights_PlanC_L39_KV": [round(float(w), 4) for w in meta_3.coef_[0]],
        "lynx_cal_auroc": round(float(roc_auc_score(cal_ly_y, cal_ly_p)), 4),
        "lynx_conformal_taus": lynx_taus,
    }
    print(f"[Cal] {json.dumps(cal_summary, indent=2)}", flush=True)

    # 3. Evaluate ALL 4 untouched test splits!
    results = {"calibration": cal_summary, "splits": {}}
    for sp in ("test_gsm8k", "test_math500", "test_aime", "livecodebench_v5"):
        is_math = (sp != "livecodebench_v5")
        traces, h_mat = ev.load_split_merged(probe_dir, feat_dir, sp)

        g_y, g_g1, g_ch2_1, g_ch2_3, g_kv3 = [], [], [], [], []
        r_y, r_ly, r_deer = [], [], []
        for t in traces:
            for c in t["ckpts"]:
                hx = h_sc.transform(h_mat[int(c["hidden_row_idx"])].reshape(1, -1))
                c["p_lynx"] = float(ly_clf.predict_proba(hx)[0, 1])
                if c.get("is_grid_256") and feat_cols[0] in c:
                    gx = g_sc.transform(np.asarray([[float(c[k]) for k in feat_cols]], np.float32))
                    lg_g = float(g_clf.decision_function(gx)[0])
                    lg_h = float(h_clf.decision_function(hx)[0])
                    lg_kv1 = float(c["logit_s44"])
                    lg_kv3 = (float(c["logit_s42"]) + float(c["logit_s43"]) + float(c["logit_s44"])) / 3.0
                    c["p_g1"] = float(g_clf.predict_proba(gx)[0, 1])
                    c["p_ch2_1"] = float(meta_1.predict_proba(sc_m1.transform([[lg_g, lg_h, lg_kv1]]))[0, 1])
                    c["p_ch2_3"] = float(meta_3.predict_proba(sc_m3.transform([[lg_g, lg_h, lg_kv3]]))[0, 1])
                    g_y.append(int(c["y_ckpt_corr"]))
                    g_g1.append(c["p_g1"])
                    g_ch2_1.append(c["p_ch2_1"])
                    g_ch2_3.append(c["p_ch2_3"])
                    g_kv3.append(lg_kv3)
                else:
                    c["p_g1"] = c["p_ch2_1"] = c["p_ch2_3"] = 0.0
                if c.get("is_native_refl"):
                    r_y.append(int(c["y_ckpt_corr"]))
                    r_ly.append(c["p_lynx"])
                    r_deer.append(float(c["trial_conf"]))

        pm = {
            "n_grid_256_ckpts": len(g_y),
            "n_native_refl_ckpts": len(r_y),
            "ch1_planc_grid256_auroc": round(float(roc_auc_score(g_y, g_g1)), 4),
            "ch2_kv_only_3seed_auroc": round(float(roc_auc_score(g_y, g_kv3)), 4),
            "ch2_fused_1seed_auroc": round(float(roc_auc_score(g_y, g_ch2_1)), 4),
            "ch2_fused_3seed_auroc": round(float(roc_auc_score(g_y, g_ch2_3)), 4),
            "ch2_fused_3seed_brier": round(float(brier_score_loss(g_y, g_ch2_3)), 4),
            "lynx_refl_auroc": round(float(roc_auc_score(r_y, r_ly)), 4),
            "deer_conf_refl_auroc": round(float(roc_auc_score(r_y, r_deer)), 4),
        }

        pols = {}
        pols["Full_Budget"] = ev.summarize(traces, [{"corr": t["ref_corr"], "total_tokens": t["ref_total"], "verify_calls": 0, "rej_trial_tokens": 0, "stopped": False} for t in traces], 10000, 42)
        pols["Budget_1024"] = ev.summarize(traces, ev.eval_budget(traces, 1024), 10000, 42)
        pols["Budget_2048"] = ev.summarize(traces, ev.eval_budget(traces, 2048), 10000, 42)
        if is_math:
            pols["AnsConv_k2"] = ev.summarize(traces, ev.eval_ansconv(traces, 2), 10000, 42)
            pols["AnsConv_k3"] = ev.summarize(traces, ev.eval_ansconv(traces, 3), 10000, 42)
        pols["DEER_0.90"] = ev.summarize(traces, ev.eval_deer(traces, 0.90, True), 10000, 42)
        pols["DEER_0.95"] = ev.summarize(traces, ev.eval_deer(traces, 0.95, True), 10000, 42)
        pols["DEER_0.99"] = ev.summarize(traces, ev.eval_deer(traces, 0.99, True), 10000, 42)
        pols["CoDE_Stop_0.97"] = ev.summarize(traces, ev.eval_codestop(traces, 0.97, 0.85, 3, is_math=is_math), 10000, 42)
        pols["LYNX_a0.10"] = ev.summarize(traces, ev.eval_lynx(traces, lynx_taus["alpha_0.10"]), 10000, 42)
        pols["LYNX_a0.05"] = ev.summarize(traces, ev.eval_lynx(traces, lynx_taus["alpha_0.05"]), 10000, 42)
        pols["Gate1_Only_t0.60"] = ev.summarize(traces, ev.eval_kv_policy(traces, "g1_only", tau1=0.60, w=1), 10000, 42)

        for t2 in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
            pols[f"OTV_fused3_t{t2:.2f}"] = ev.summarize(traces, ev.eval_kv_policy(traces, "otv_every", p_key="p_ch2_3", tau2=t2), 10000, 42)
            pols[f"DualGate_w1_1seed_t{t2:.2f}"] = ev.summarize(traces, ev.eval_kv_policy(traces, "dualgate", p_key="p_ch2_1", tau1=0.50, tau2=t2, w=1), 10000, 42)
            pols[f"DualGate_w1_3seed_t{t2:.2f}"] = ev.summarize(traces, ev.eval_kv_policy(traces, "dualgate", p_key="p_ch2_3", tau1=0.50, tau2=t2, w=1), 10000, 42)
            pols[f"DualGate_w2_3seed_t{t2:.2f}"] = ev.summarize(traces, ev.eval_kv_policy(traces, "dualgate", p_key="p_ch2_3", tau1=0.50, tau2=t2, w=2), 10000, 42)

        # MATH-500 L1-L5 elasticity at DualGate_w1_3seed_t0.70
        lvl_bd = None
        if sp == "test_math500":
            lvl_bd = {}
            dg_o = ev.eval_kv_policy(traces, "dualgate", p_key="p_ch2_3", tau1=0.50, tau2=0.70, w=1)
            for lvl in sorted({t["level"] for t in traces if t["level"] is not None}):
                st = [t for t in traces if t["level"] == lvl]
                so = [o for t, o in zip(traces, dg_o) if t["level"] == lvl]
                lvl_bd[f"L{lvl}"] = ev.summarize(st, so, 2000, 42)

        results["splits"][sp] = {"probe_metrics": pm, "policies": pols, "level_breakdown": lvl_bd}
        print(f"\n=== [{sp}] AUROC: Ch2_Fused3={pm['ch2_fused_3seed_auroc']} | Ch2_Fused1={pm['ch2_fused_1seed_auroc']} | Ch1_PlanC={pm['ch1_planc_grid256_auroc']} | LYNX={pm['lynx_refl_auroc']} | DEER={pm['deer_conf_refl_auroc']} ===", flush=True)
        for k in ["Full_Budget", "Budget_1024", "Budget_2048", "AnsConv_k3", "DEER_0.95", "CoDE_Stop_0.97", "LYNX_a0.10", "OTV_fused3_t0.70", "DualGate_w1_3seed_t0.65", "DualGate_w1_3seed_t0.70", "DualGate_w1_3seed_t0.75", "DualGate_w1_1seed_t0.70"]:
            if k in pols:
                v = pols[k]
                print(f"  {k:25s}: acc={v['acc_pct']:6.2f}% ({v['delta_pp']:+5.2f}pp, CI {v['ci95_pp']}) | tok={v['mean_total_tokens']:6.1f} | save={v['token_save_pct']:+6.2f}% | calls={v['mean_verify_calls']:4.2f}", flush=True)

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Final Qwen4 Eval] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
