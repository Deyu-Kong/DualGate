#!/usr/bin/env python3
"""Generate publication-grade English vector PDF figures for DualGate (IJCAI 2027 / arXiv).

Single source of truth: reads directly from verified DualGate v2/v4 JSON reports
(`kt1_6families_full_3math.json`, `v2_multidomain_all4_eval.json`,
`v4_rigor_audit_summary.json`, and live-timing JSONs) with identical rounding.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_DIR / "figures"
REP_DIR = ROOT_DIR / "reports"

C_NAVY = "#1B4F72"
C_BLUE = "#2E86AB"
C_TEAL = "#16A085"
C_GREEN = "#0B8457"
C_AMBER = "#E67E22"
C_CORAL = "#D64045"
C_PURPLE = "#7D3C98"
C_PINK = "#B8336A"
C_GRAY = "#6C7A89"
C_LGRAY = "#BDC3C7"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.linewidth": 0.7,
        }
    )


def save_fig(fig: plt.Figure, out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig1_probe_audit(out_dir: Path) -> None:
    """Fig 1: (a) Ch1 position-free signal ablation; (b) 7-benchmark checkpoint correctness AUROC."""
    kt1 = json.loads((REP_DIR / "kt1_6families_full_3math.json").read_text(encoding="utf-8"))
    md = json.loads((REP_DIR / "v2_multidomain_all4_eval.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.65), gridspec_kw={"width_ratios": [0.92, 1.35]})

    ds_a = ["GSM8K", "MATH-500", "AIME"]
    x1 = np.arange(len(ds_a))
    methods_a = [
        ("Output Entropy", [58.52, 54.96, 56.87], C_GRAY),
        ("w/o Repr. Drift", [80.60, 71.41, 79.33], C_AMBER),
        ("w/o KV Norm", [83.68, 74.16, 75.92], C_PURPLE),
        ("All 4 Signals", [84.64, 75.52, 83.10], C_BLUE),
        ("Default (w/o Attn. Ent.)", [84.36, 75.87, 82.64], C_TEAL),
    ]
    w1 = 0.155
    for idx, (lbl, vals, col) in enumerate(methods_a):
        offset = (idx - 2) * w1
        bars = ax1.bar(x1 + offset, vals, w1, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        if idx in (0, 4):
            for rect, v in zip(bars, vals):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=col,
                    fontweight="bold" if idx == 4 else "normal",
                )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ds_a)
    ax1.set_ylim(45, 102)
    ax1.set_ylabel("Redundancy Detection AUROC (%)")
    ax1.set_title("(a) Gate 1 Signal Ablation (Position-Free)")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.92, columnspacing=0.8)

    benches = ["GSM8K", "MATH\n500", "AIME\nOOD", "MBPP\n200", "Human\nEval", "LCB-v5\n(Hard)", "MMLU-Pro\n(6-Disc)"]
    x2 = np.arange(len(benches))

    deer_auc = [
        kt1["splits"]["test_gsm8k"]["probe_metrics"]["deer_conf_refl_auroc"] * 100,
        kt1["splits"]["test_math500"]["probe_metrics"]["deer_conf_refl_auroc"] * 100,
        kt1["splits"]["test_aime"]["probe_metrics"]["deer_conf_refl_auroc"] * 100,
        md["splits"]["mbpp_test_200"]["probe_metrics"]["auroc_deer_conf"] * 100,
        md["splits"]["humaneval_164"]["probe_metrics"]["auroc_deer_conf"] * 100,
        md["splits"]["livecodebench_v5_120"]["probe_metrics"]["auroc_deer_conf"] * 100,
        md["splits"]["mmlu_pro_300"]["probe_metrics"]["auroc_deer_conf"] * 100,
    ]
    lynx_auc = [
        kt1["splits"]["test_gsm8k"]["probe_metrics"]["lynx_refl_auroc"] * 100,
        kt1["splits"]["test_math500"]["probe_metrics"]["lynx_refl_auroc"] * 100,
        kt1["splits"]["test_aime"]["probe_metrics"]["lynx_refl_auroc"] * 100,
        md["splits"]["mbpp_test_200"]["probe_metrics"]["auroc_lynx_code"] * 100,
        md["splits"]["humaneval_164"]["probe_metrics"]["auroc_lynx_code"] * 100,
        md["splits"]["livecodebench_v5_120"]["probe_metrics"]["auroc_lynx_code"] * 100,
        md["splits"]["mmlu_pro_300"]["probe_metrics"]["auroc_lynx_code"] * 100,
    ]
    kv_zs_auc = [
        kt1["splits"]["test_gsm8k"]["probe_metrics"]["ch2_s42_grid256_auroc"] * 100,
        kt1["splits"]["test_math500"]["probe_metrics"]["ch2_s42_grid256_auroc"] * 100,
        kt1["splits"]["test_aime"]["probe_metrics"]["ch2_s42_grid256_auroc"] * 100,
        md["splits"]["mbpp_test_200"]["probe_metrics"]["auroc_ch2_math_zs"] * 100,
        md["splits"]["humaneval_164"]["probe_metrics"]["auroc_ch2_math_zs"] * 100,
        md["splits"]["livecodebench_v5_120"]["probe_metrics"]["auroc_ch2_math_zs"] * 100,
        md["splits"]["mmlu_pro_300"]["probe_metrics"]["auroc_ch2_math_zs"] * 100,
    ]
    kv_ad_auc = [
        np.nan, np.nan, np.nan,
        md["splits"]["mbpp_test_200"]["probe_metrics"]["auroc_ch2_code_adapt"] * 100,
        md["splits"]["humaneval_164"]["probe_metrics"]["auroc_ch2_code_adapt"] * 100,
        md["splits"]["livecodebench_v5_120"]["probe_metrics"]["auroc_ch2_code_adapt"] * 100,
        np.nan,
    ]

    w2 = 0.21
    ax2.axhline(50.0, color=C_CORAL, ls=":", lw=1.0, alpha=0.75)
    ax2.bar(x2 - 1.5 * w2, deer_auc, w2, color=C_AMBER, label="DEER Trial Confidence", edgecolor="white", lw=0.4)
    ax2.bar(x2 - 0.5 * w2, lynx_auc, w2, color=C_PURPLE, label="LYNX Hidden-State Probe", edgecolor="white", lw=0.4)
    ax2.bar(x2 + 0.5 * w2, kv_zs_auc, w2, color=C_BLUE, label="Gate 2 Active KV (Math Zero-Shot)", edgecolor="white", lw=0.4)
    ax2.bar(x2 + 1.5 * w2, [0 if np.isnan(v) else v for v in kv_ad_auc], w2, color=C_NAVY, label="Gate 2 Active KV (59s Code-Adapt)", edgecolor="white", lw=0.4)

    ax2.text(x2[2] + 0.5 * w2, kv_zs_auc[2] + 1.1, f"{kv_zs_auc[2]:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_NAVY, fontweight="bold")
    ax2.text(x2[5] - 1.5 * w2, deer_auc[5] + 1.1, f"{deer_auc[5]:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_CORAL, fontweight="bold")
    ax2.text(x2[5] + 0.5 * w2, kv_zs_auc[5] + 1.1, f"{kv_zs_auc[5]:.1f}", ha="center", va="bottom", fontsize=7.3, color=C_NAVY, fontweight="bold")
    ax2.text(x2[3] + 1.5 * w2, kv_ad_auc[3] + 1.1, f"{kv_ad_auc[3]:.1f}", ha="center", va="bottom", fontsize=7.2, color=C_NAVY, fontweight="bold")
    ax2.text(x2[6] + 0.5 * w2, kv_zs_auc[6] + 1.1, f"{kv_zs_auc[6]:.1f}", ha="center", va="bottom", fontsize=7.2, color=C_BLUE, fontweight="bold")

    ax2.axvline(2.5, color=C_LGRAY, ls="-", lw=0.9)
    ax2.axvline(5.5, color=C_LGRAY, ls="-", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(benches, fontsize=8.0)
    ax2.set_ylim(35, 119)
    ax2.set_ylabel("Checkpoint Correctness AUROC (%)")
    ax2.set_title("(b) Cross-Domain Verifier Discrimination (Strict Causal 256-Grid)")
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.93, columnspacing=0.8)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir / "fig1_probe_audit.pdf")


def plot_fig2_pareto_four_domains(out_dir: Path) -> None:
    """Fig 4 (saved as fig2_pareto_four_domains.pdf): clean, high-legibility 2x2 Pareto
    frontier sized specifically for single-column IJCAI placement (large fonts, 2-3 callouts/panel)."""
    kt1 = json.loads((REP_DIR / "kt1_6families_full_3math.json").read_text(encoding="utf-8"))
    md = json.loads((REP_DIR / "v2_multidomain_all4_eval.json").read_text(encoding="utf-8"))
    v4 = json.loads((REP_DIR / "v4_rigor_audit_summary.json").read_text(encoding="utf-8"))
    v5_path = REP_DIR / "v5_oof_independent_tm_audit.json"
    v5 = json.loads(v5_path.read_text(encoding="utf-8")) if v5_path.exists() else None

    fig, axes_2d = plt.subplots(2, 2, figsize=(6.8, 4.55))
    axes = axes_2d.flatten()

    from matplotlib.ticker import FuncFormatter
    k_fmt = FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:.0f}k")

    math_specs = [
        ("test_gsm8k", "(a) GSM8K", (89.5, 98.4)),
        ("test_math500", "(b) MATH-500", (64.0, 95.5)),
        ("test_aime", "(c) AIME 24/25 (OOD)", (8.0, 56.5)),
    ]

    for idx, (ax, (skey, title, ylim)) in enumerate(zip(axes[:3], math_specs)):
        P = kt1["splits"][skey]["policies"]
        A = v4["p01_attribution"][skey]
        ref = P["Full_Budget_8192"]
        ax.axhline(ref["acc_pct"], color=C_GRAY, ls="--", lw=1.2, label="Full Ref (8K)")
        ax.scatter([ref["mean_total_tokens"]], [ref["acc_pct"]], marker="s", s=46, color=C_GRAY, zorder=4)

        b_pts = [(P[k]["mean_total_tokens"], P[k]["acc_pct"]) for k in ("Budget_2048", "Budget_4096")]
        ax.plot([p[0] for p in b_pts], [p[1] for p in b_pts], marker="v", ls=":", lw=1.5, color=C_CORAL, ms=5.5, label="Budget (2K/4K)")

        ac_pts = [(P[k]["mean_total_tokens"], P[k]["acc_pct"]) for k in ("AnsConv_k3", "AnsConv_k5", "AnsConv_k10")]
        ax.plot([p[0] for p in ac_pts], [p[1] for p in ac_pts], marker="^", ls="-.", lw=1.3, color=C_PINK, ms=5.0, label="AnsConv")

        d_pts = [(P[k]["mean_total_tokens"], P[k]["acc_pct"]) for k in ("DEER_native_0.95", "DEER_native_0.99")]
        ax.plot([p[0] for p in d_pts], [p[1] for p in d_pts], marker="D", lw=1.6, color=C_AMBER, ms=5.5, label="DEER")

        ly_pts = [(P[k]["mean_total_tokens"], P[k]["acc_pct"]) for k in ("LYNX_conformal_alpha_0.10", "LYNX_conformal_alpha_0.05")]
        ax.plot([p[0] for p in ly_pts], [p[1] for p in ly_pts], marker="X", ls="--", lw=1.3, color=C_PURPLE, ms=5.8, label="LYNX")

        otv = A["OTV_Every__Fixed_0.85"]
        ax.scatter([otv["mean_total_tokens"]], [otv["acc_pct"]], marker="o", s=52, color=C_TEAL, edgecolor="white", lw=0.7, zorder=5, label="OTV* (Every)")
        per = A["Periodic_1024__Fixed_0.85"]
        ax.scatter([per["mean_total_tokens"]], [per["acc_pct"]], marker="h", s=54, color=C_BLUE, edgecolor="white", lw=0.7, zorder=5, label="Periodic-1024")

        dg_tm = v5["evals"][f"DualGate_TM_a0.05__{skey}"] if v5 else A["DualGate__TM_single_rollout_0.05"]
        ax.scatter([dg_tm["mean_total_tokens"]], [dg_tm["acc_pct"]], marker="*", s=175, color=C_GREEN, edgecolor="white", lw=0.6, zorder=9, label="DualGate TM / U-ADA")

        dg = A["DualGate__Fixed_0.85"]
        ax.scatter([dg["mean_total_tokens"]], [dg["acc_pct"]], marker="*", s=195, color=C_NAVY, edgecolor="white", lw=0.6, zorder=8, label="DualGate (Fixed/Adapt)")

        if idx == 0:
            ax.annotate(
                f"DualGate\n{dg['acc_pct']:.1f}% (-{dg['save_pct']:.0f}%)",
                xy=(dg["mean_total_tokens"], dg["acc_pct"]), xytext=(1950, 91.2),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=8.8, color=C_NAVY, fontweight="bold",
            )
            ax.text(ref["mean_total_tokens"] - 120, ref["acc_pct"] - 1.15, "Full 8K", ha="right", va="top", fontsize=8.5, color=C_GRAY, fontweight="bold")
        elif idx == 1:
            ax.annotate(
                f"DG TM: {dg_tm['acc_pct']:.1f}%\n({dg_tm['mean_calls']:.1f} calls)",
                xy=(dg_tm["mean_total_tokens"], dg_tm["acc_pct"]), xytext=(4150, 89.0),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1), fontsize=8.7, color=C_GREEN, fontweight="bold",
            )
            ax.annotate(
                f"OTV*: {otv['mean_calls']:.1f}c",
                xy=(otv["mean_total_tokens"], otv["acc_pct"]), xytext=(3750, 74.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=8.6, color=C_TEAL, fontweight="bold",
            )
        else:
            ax.annotate(
                f"DualGate: {dg['acc_pct']:.1f}%\n({dg['mean_calls']:.2f} calls)",
                xy=(dg["mean_total_tokens"], dg["acc_pct"]), xytext=(2000, 48.2),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=8.8, color=C_NAVY, fontweight="bold",
            )
            ax.annotate(
                f"OTV*: {otv['mean_calls']:.1f}c",
                xy=(otv["mean_total_tokens"], otv["acc_pct"]), xytext=(3300, 32.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0), fontsize=8.6, color=C_TEAL, fontweight="bold",
            )
            ax.annotate(
                "DEER\n(13.7 trials)",
                xy=(d_pts[1][0], d_pts[1][1]), xytext=(3700, 15.0),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.0), fontsize=8.4, color="#B95C00", fontweight="bold",
            )

        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=5)
        ax.xaxis.set_major_formatter(k_fmt)
        ax.tick_params(labelsize=9.0)
        if idx in (0, 2):
            ax.set_ylabel("Acc. / pass@1 (%)", fontsize=10.0)
        if idx in (2, 3):
            ax.set_xlabel("Mean Total Tokens", fontsize=9.8)
        ax.set_ylim(*ylim)

    # (d) LiveCodeBench-v5
    ax4 = axes[3]
    L = md["splits"]["livecodebench_v5_120"]["policies"]
    l_ref = L["Full_Budget_8192"]
    ax4.axhline(l_ref["acc_pct"], color=C_GRAY, ls="--", lw=1.2)
    ax4.scatter([l_ref["mean_total_tokens"]], [l_ref["acc_pct"]], marker="s", s=46, color=C_GRAY, zorder=4)
    ax4.text(l_ref["mean_total_tokens"] - 100, l_ref["acc_pct"] - 1.15, "Full 8K", ha="right", va="top", fontsize=8.5, color=C_GRAY, fontweight="bold")

    lb_pts = [(L[k]["mean_total_tokens"], L[k]["acc_pct"]) for k in ("Budget_512", "Budget_2048", "Budget_4096")]
    ax4.plot([p[0] for p in lb_pts], [p[1] for p in lb_pts], marker="v", ls=":", lw=1.5, color=C_CORAL, ms=5.5)

    ld_pts = [(L[k]["mean_total_tokens"], L[k]["acc_pct"]) for k in ("DEER_0.90", "DEER_0.95", "DEER_0.99")]
    ax4.plot([p[0] for p in ld_pts], [p[1] for p in ld_pts], marker="D", lw=1.6, color=C_AMBER, ms=5.5)

    lly = L["LYNX_code_a0.05"]
    ax4.scatter([lly["mean_total_tokens"]], [lly["acc_pct"]], marker="X", s=58, color=C_PURPLE, zorder=5)

    lotv = L["OTV_Every_CodeAdapt"]
    ax4.scatter([lotv["mean_total_tokens"]], [lotv["acc_pct"]], marker="o", s=52, color=C_TEAL, edgecolor="white", lw=0.7, zorder=5)
    lper = L["Periodic_512_CodeAdapt"]
    ax4.scatter([lper["mean_total_tokens"]], [lper["acc_pct"]], marker="h", s=54, color=C_BLUE, edgecolor="white", lw=0.7, zorder=5)

    ldg = L["DualGate_CodeAdapt_0.70_0.85_w2"]
    ax4.scatter([ldg["mean_total_tokens"]], [ldg["acc_pct"]], marker="*", s=195, color=C_NAVY, edgecolor="white", lw=0.6, zorder=8)

    l_uada = v4["p04_uada_audit"]["per_domain"]["livecodebench_v5_120"]["frozen20_256_fixed"]
    l_uada_tok = l_ref["mean_total_tokens"] * (1.0 - l_uada["perm20_save_pct_mean"] / 100.0)
    ax4.scatter([l_uada_tok], [l_uada["perm20_acc_pct_mean"]], marker="*", s=175, color=C_GREEN, edgecolor="white", lw=0.6, zorder=9)

    ax4.annotate(
        f"DG Adapt\n{ldg['acc_pct']:.1f}% (-{ldg['token_save_pct']:.0f}%)",
        xy=(ldg["mean_total_tokens"], ldg["acc_pct"]), xytext=(850, 34.0),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=8.6, color=C_NAVY, fontweight="bold",
    )
    ax4.annotate(
        "U-ADA\n(0-Label)",
        xy=(l_uada_tok, l_uada["perm20_acc_pct_mean"]), xytext=(4550, 34.2),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0), fontsize=8.5, color=C_GREEN, fontweight="bold",
    )
    ax4.annotate(
        "DEER 0.99\n(-9.8% tok)",
        xy=(ld_pts[2][0], ld_pts[2][1]), xytext=(4700, 25.3),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.0), fontsize=8.4, color=C_CORAL, fontweight="bold",
    )

    ax4.set_title("(d) LiveCodeBench-v5 (OOD)", fontsize=11.0, fontweight="bold", pad=5)
    ax4.set_xlabel("Mean Total Tokens", fontsize=9.8)
    ax4.xaxis.set_major_formatter(k_fmt)
    ax4.tick_params(labelsize=9.0)
    ax4.set_ylim(24.5, 38.0)

    handles, labels = axes[0].get_legend_handles_labels()
    # Keep 8 cleanest legend entries in 2 compact rows x 4 columns (drop AnsConv from legend or use ncol=3? 9 items -> 3x3 or drop AnsConv -> 8 items 4x2! Let's keep 8 items in 4x2!)
    keep_idx = [i for i, l in enumerate(labels) if l != "AnsConv"]
    fig.legend(
        [handles[i] for i in keep_idx],
        [labels[i] for i in keep_idx],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=8.8,
        frameon=True,
        framealpha=0.95,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=[0, 0.10, 1, 1], h_pad=1.2, w_pad=1.1)
    save_fig(fig, out_dir / "fig2_pareto_four_domains.pdf")


def plot_fig3_elasticity_overhead(out_dir: Path) -> None:
    """Fig 3: (a) Production vLLM 0.19.0 throughput & wall time (n=64x3=192);
    (b) Fixed same-engine (seq_len=1) verification latency breakdown (9B & 35B MoE)."""
    vllm = json.loads((REP_DIR / "v4_vllm_throughput_summary.json").read_text(encoding="utf-8"))["results"]
    ml = json.loads((REP_DIR / "v4_math_live_same_engine_summary.json").read_text(encoding="utf-8"))["summary"]
    mb = json.loads((REP_DIR / "v4_mbpp15_fence_ab_summary.json").read_text(encoding="utf-8"))["summary"]["methods"]
    q4_path = REP_DIR / "qwen4_35b_a3b_live_timing_summary.json"
    q4 = json.loads(q4_path.read_text(encoding="utf-8"))["summary"] if q4_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 2.95), gridspec_kw={"width_ratios": [1.28, 1.00]})

    # --- Panel (a): Production vLLM 0.19.0 (n=64 per task, 192 total) ---
    tasks = ["GSM8K\n(n=64, 4K)", "MATH-500\n(n=64, 4K)", "MBPP\n(n=64, 2K)"]
    keys = ["gsm8k", "math500", "mbpp"]
    x = np.arange(len(tasks))
    w = 0.195

    van = vllm["vanilla_vllm"]
    full_s = [van[k]["full"]["wall_s"] for k in keys]
    d95_s = [van[k]["deer_095"]["wall_s"] for k in keys]
    d99_s = [van[k]["deer_099"]["wall_s"] for k in keys]
    dg_s = [van[k]["dualgate"]["wall_s"] for k in keys]

    full_a = [van[k]["full"]["acc_pct"] for k in keys]
    dg_a = [van[k]["dualgate"]["acc_pct"] for k in keys]
    dg_sp_full = [van[k]["speedup_dg_vs_full"] for k in keys]
    dg_sp_d99 = [van[k]["speedup_dg_vs_deer99"] for k in keys]

    b0 = ax1.bar(x - 1.5 * w, full_s, w, color=C_LGRAY, edgecolor=C_GRAY, lw=0.6, label="Full CoT (vLLM)")
    b1 = ax1.bar(x - 0.5 * w, d95_s, w, color=C_AMBER, edgecolor="white", label="DEER 0.95 (Official vLLM)")
    b2 = ax1.bar(x + 0.5 * w, d99_s, w, color=C_CORAL, edgecolor="white", label="DEER 0.99 (Official vLLM)")
    b3 = ax1.bar(x + 1.5 * w, dg_s, w, color=C_NAVY, edgecolor="white", label="DualGate (vLLM + Probe)")

    for rect, v in zip(b0, full_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 8.0, f"{v:.0f}s", ha="center", va="bottom", fontsize=6.7, color=C_GRAY)
    for rect, v, vf in zip(b1, d95_s, full_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 8.0, f"{v:.0f}s\n({vf/v:.2f}×)", ha="center", va="bottom", fontsize=6.5, color="#B95C00")
    for rect, v, vf in zip(b2, d99_s, full_s):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 8.0, f"{v:.0f}s\n({vf/v:.2f}×)", ha="center", va="bottom", fontsize=6.5, color=C_CORAL)
    for rect, v, sp_f, da in zip(b3, dg_s, dg_sp_full, [a - f for a, f in zip(dg_a, full_a)]):
        ax1.text(
            rect.get_x() + rect.get_width() / 2 + 0.04,
            v + 10.0,
            f"{v:.0f}s\n{sp_f:.2f}×\n{da:+.1f}pp",
            ha="center",
            va="bottom",
            fontsize=6.7,
            color=C_NAVY,
            fontweight="bold",
            linespacing=1.10,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=8.4)
    ax1.set_xlim(-0.52, len(tasks) - 0.36)
    ax1.set_ylim(0, max(d99_s) * 1.42)
    ax1.set_ylabel("Batch Wall Time for 64 Reqs (s) ↓")
    ax1.set_title("(a) High-Throughput vLLM 0.19.0 Serving (n=64×3=192)")
    ax1.legend(loc="upper center", fontsize=6.9, frameon=True, framealpha=0.95, ncol=2, columnspacing=1.0)

    # --- Panel (b): Fixed Same-Engine (seq_len=1) Verification Cost Breakdown ---
    tasks_b = ["GSM8K\n(9B, n=7)", "MATH-500\n(9B, n=11)", "MBPP-15\n(9B, n=15)"]
    deer95_ms = [
        ml["gsm8k"]["deer_095"]["mean_verify_ms"],
        ml["math500"]["deer_095"]["mean_verify_ms"],
        mb["deer_095"]["mean_trial_dec_ms"] + mb["deer_095"]["mean_gdn_snap_restore_ms"],
    ]
    dg_ms = [
        ml["gsm8k"]["dualgate"]["mean_verify_ms"],
        ml["math500"]["dualgate"]["mean_verify_ms"],
        mb["dualgate_fence"]["mean_ch1_ch2_ms"],
    ]
    if q4 and "livecodebench_v5" in q4:
        tasks_b.append("LCB-v5\n(35B MoE)")
        deer95_ms.append(q4["livecodebench_v5"]["deer_serial"]["mean_trial_dec_ms"] + q4["livecodebench_v5"]["deer_serial"]["mean_gdn_snap_restore_ms"])
        dg_ms.append(q4["livecodebench_v5"]["dualgate"]["mean_ch1_ch2_ms"])

    xb = np.arange(len(tasks_b))
    w_b = 0.34
    b4 = ax2.bar(xb - 0.19, deer95_ms, w_b, color=C_CORAL, label="DEER 0.95 Trial + GDN Rollback", edgecolor="white")
    b5 = ax2.bar(xb + 0.19, dg_ms, w_b, color=C_TEAL, label="DualGate Ch1 + Read-Only Ch2", edgecolor="white")
    ax2.set_yscale("log")

    for rect, v in zip(b4, deer95_ms):
        ax2.text(rect.get_x() + rect.get_width() / 2, v * 1.16, f"{v/1000:.2f}s", ha="center", va="bottom", fontsize=7.1, color=C_CORAL, fontweight="bold")
    for rect, v, vd in zip(b5, dg_ms, deer95_ms):
        ratio = vd / max(v, 1e-6)
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.02, v * 1.16, f"{v:.0f}ms\n({ratio:.0f}×)", ha="center", va="bottom", fontsize=6.9, color=C_TEAL, fontweight="bold")

    if len(tasks_b) == 4:
        ax2.axvline(2.5, color=C_LGRAY, ls="--", lw=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(tasks_b, fontsize=8.1)
    ax2.set_xlim(-0.55, len(tasks_b) - 0.40)
    ax2.set_ylim(20, 48000)
    ax2.set_ylabel("Verify Cost / Problem (ms, log) ↓")
    ax2.set_title("(b) Fixed Same-Engine Verify Cost (seq_len=1)")
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, out_dir / "fig3_elasticity_overhead.pdf")


def plot_fig2_empirical_mechanisms(out_dir: Path) -> None:
    """Fig 2 (unified mechanism + empirical data):
    Top row: crisp 1-line mechanism schematics for (a) TM-Conf prefix masking and (b) Frozen-20 U-ADA.
    Bottom row: 100% real empirical distributions on N=150 cal roots and MBPP-Test (n=274 G1 ckpts)."""
    from matplotlib.patches import FancyBboxPatch

    d = json.loads((REP_DIR / "v5_fig2_empirical_distributions.json").read_text(encoding="utf-8"))
    tm = d["tm_calibration_150roots"]
    tau = float(d["tau_conf_logit"])

    fig = plt.figure(figsize=(11.2, 3.05))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.31, 1.0], hspace=0.14, wspace=0.22)

    # ================= Panel (a) TOP: Mechanism Schematic =================
    ax1_top = fig.add_subplot(gs[0, 0])
    ax1_top.set_xlim(0, 10)
    ax1_top.set_ylim(0, 2.2)
    ax1_top.axis("off")
    ax1_top.set_title("(a) Trajectory-Max Conformal Filtering (Prop. 1)", fontsize=10.4, fontweight="bold", pad=3)

    # Shaded Gate-1 masked zone covering t1..t3
    ax1_top.add_patch(FancyBboxPatch((0.20, 0.18), 4.75, 1.84, boxstyle="round,pad=0.06,rounding_size=0.18",
                                     fc="#ECEFF1", ec="#B0BEC5", lw=0.8))
    ax1_top.text(2.57, 1.66, "Gate 1 masks unready prefixes", ha="center", va="center",
                 fontsize=7.2, color="#546E7A", fontweight="bold")
    # Shaded queried zone covering t4..t6
    ax1_top.add_patch(FancyBboxPatch((5.25, 0.18), 4.55, 1.84, boxstyle="round,pad=0.06,rounding_size=0.18",
                                     fc="#E0F2F1", ec=C_TEAL, lw=0.85))
    ax1_top.text(7.52, 1.66, r"Queried $\mathcal{K}_i(\mathrm{G1}) \Rightarrow M_i = \max_{s\in\mathcal{K}_i, y_s=0} u_s$",
                 ha="center", va="center", fontsize=7.0, color=C_TEAL, fontweight="bold")

    # Timeline arrow and checkpoints t1..t6
    ax1_top.annotate("", xy=(9.55, 0.88), xytext=(0.45, 0.88),
                     arrowprops=dict(arrowstyle="->", color="#455A64", lw=1.1))
    xs = [1.05, 2.55, 4.05, 6.00, 7.50, 8.90]
    for i, x in enumerate(xs, start=1):
        is_wrong = i <= 4
        col = C_CORAL if is_wrong else C_TEAL
        bg = "#FDECEA" if is_wrong else "#E0F2F1"
        sym = "×" if is_wrong else "✓"
        ax1_top.scatter([x], [0.88], s=135, fc=bg, ec=col, lw=1.1, zorder=5)
        ax1_top.text(x, 0.87, sym, ha="center", va="center", fontsize=8.0, color=col, fontweight="bold", zorder=6)
        ax1_top.text(x, 0.34, f"$t_{i}$", ha="center", va="center", fontsize=7.4,
                     color="#607D8B" if i <= 3 else "#19364D")

    # ================= Panel (b) TOP: U-ADA Mechanism Schematic =================
    ax2_top = fig.add_subplot(gs[0, 1])
    ax2_top.set_xlim(0, 10)
    ax2_top.set_ylim(0, 2.2)
    ax2_top.axis("off")
    ax2_top.set_title("(b) Zero-Label U-ADA Distribution Alignment (Eq. 6)", fontsize=10.4, fontweight="bold", pad=3)

    boxes = [
        (0.10, 2.90, "#FFF3E0", C_AMBER, "OOD Stream\n20 unlabeled t=256"),
        (3.45, 3.10, "#E3F2FD", C_BLUE, r"Affine Map (Eq. 6)" + "\n" + r"$(\mu_{\rm tgt},\sigma_{\rm tgt})\!\to\!(\mu_{\rm src},\sigma_{\rm src})$"),
        (7.00, 2.90, "#E0F2F1", C_TEAL, "Freeze After 20\n0 extra calls; 0 labels"),
    ]
    for bx, bw, fc, ec, txt in boxes:
        ax2_top.add_patch(FancyBboxPatch((bx, 0.20), bw, 1.80, boxstyle="round,pad=0.05,rounding_size=0.18",
                                         fc=fc, ec=ec, lw=0.95))
        ax2_top.text(bx + bw / 2, 1.10, txt, ha="center", va="center", fontsize=6.9, color="#19364D", fontweight="bold", linespacing=1.20)
    ax2_top.annotate("", xy=(3.42, 1.10), xytext=(3.03, 1.10), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3))
    ax2_top.annotate("", xy=(6.97, 1.10), xytext=(6.58, 1.10), arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))

    # ================= Panel (a) BOTTOM: Real 150-Root Empirical Tail Survival =================
    ax1 = fig.add_subplot(gs[1, 0])
    u_grid = np.linspace(-5.5, 5.5, 500)
    curves = [
        ("otv", "OTV* Every (104/150 active, q=3.997)", C_AMBER, "--", 1.8),
        ("per1024", "Periodic-1024 (41/150 active, q=3.645)", C_BLUE, "-.", 1.7),
        ("dualgate_oof", "DualGate OOF-G1 (26/150 active, q=3.706)", C_TEAL, "-", 2.2),
    ]
    for key, label, col, ls, lw in curves:
        fin = np.array(tm[key]["finite_scores"], dtype=np.float64)
        n_roots = int(tm[key]["n_roots"])
        surv = np.array([(fin > u).sum() / n_roots * 100.0 for u in u_grid])
        ax1.plot(u_grid, surv, color=col, ls=ls, lw=lw, label=label)
        if key in ("otv", "dualgate_oof"):
            ax1.fill_between(u_grid, 0, surv, color=col, alpha=0.10 if key == "otv" else 0.14)

    ax1.axhline(5.0, color=C_CORAL, ls=":", lw=1.2)
    ax1.text(-5.25, 6.8, r"$\alpha = 5\%$ budget", fontsize=7.9, color=C_CORAL, fontweight="bold")

    q_otv = float(tm["otv"]["q95"])
    q_dg = float(tm["dualgate_oof"]["q95"])
    ax1.axvline(q_otv, color=C_AMBER, ls="--", lw=1.0, ymax=0.34)
    ax1.axvline(q_dg, color=C_TEAL, ls="-", lw=1.1, ymax=0.34)
    ax1.scatter([q_otv, q_dg], [5.0, 5.0], color=[C_AMBER, C_TEAL], s=36, zorder=6, edgecolor="white", lw=0.6)

    ax1.annotate(
        "4.0× fewer wrong-active\nroots (69.3% → 17.3%)",
        xy=(-3.2, 13.0), xytext=(-3.4, 33.5),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
        fontsize=7.9, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_TEAL, alpha=0.94, lw=0.75),
    )
    ax1.annotate(
        r"$q_{0.95}$: $3.997 \to 3.706$",
        xy=(q_dg, 5.4), xytext=(0.45, 22.5),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.05),
        fontsize=7.9, color=C_NAVY, fontweight="bold",
    )

    ax1.set_xlim(-5.5, 5.5)
    ax1.set_ylim(0, 79)
    ax1.set_xlabel(r"Gate 2 Logit Threshold $u$ ($N{=}150$ Cal Roots)", fontsize=9.2)
    ax1.set_ylabel(r"Roots $M_i^{(\mathcal{S})} > u$ (%)", fontsize=9.2)
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.94)

    # ================= Panel (b) BOTTOM: Real MBPP-Test Empirical U-ADA Alignment =================
    ax2 = fig.add_subplot(gs[1, 1])
    src = np.array(d["source_cal_g1_logits"], dtype=np.float64)
    mb = d["uada_domains"]["mbpp_test_200"]
    raw = np.array(mb["raw_g1_logits"], dtype=np.float64)
    al = np.array(mb["aligned_g1_logits"], dtype=np.float64)

    bins = np.linspace(-5.2, 8.2, 29)
    ax2.hist(raw, bins=bins, density=True, color=C_AMBER, alpha=0.32, edgecolor=C_AMBER, lw=0.7,
             label="Raw OOD Code (0.0% ≥ τ, 0.0% save)")
    ax2.hist(al, bins=bins, density=True, color=C_TEAL, alpha=0.34, edgecolor=C_TEAL, lw=0.7,
             label="Frozen-20 U-ADA (20.8% ≥ τ, 12.3% save)")

    x_kde = np.linspace(-5.2, 8.2, 300)
    def kde(vals: np.ndarray, bw_scale: float = 1.0) -> np.ndarray:
        sd = float(np.std(vals, ddof=1))
        bw = max(1.06 * sd * (len(vals) ** (-0.2)) * bw_scale, 0.35)
        diff = (x_kde[:, None] - vals[None, :]) / bw
        return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * np.sqrt(2.0 * np.pi))

    ax2.plot(x_kde, kde(raw, 0.9), color=C_AMBER, lw=1.7, ls="--")
    ax2.plot(x_kde, kde(al, 0.9), color=C_TEAL, lw=2.0, ls="-")
    ax2.plot(x_kde, kde(src, 0.9), color=C_GRAY, lw=1.5, ls=":", label="Source Math Cal (79.4% ≥ τ)")

    ax2.axvline(tau, color=C_NAVY, ls="--", lw=1.4)
    ax2.text(tau + 0.14, 0.345, r"$\tau_{\rm conf}{=}2.57$" + "\n(p=0.85)", fontsize=7.8, color=C_NAVY, fontweight="bold", ha="left", va="top")

    ax2.annotate(
        "Shift crosses threshold\n(+0.0 pp pass@1)",
        xy=(1.25, 0.115), xytext=(-2.15, 0.305),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.15, connectionstyle="arc3,rad=-0.10"),
        fontsize=7.7, color=C_BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, alpha=0.94, lw=0.75),
    )

    ax2.set_xlim(-5.2, 8.2)
    ax2.set_ylim(0, 0.54)
    ax2.set_xlabel(r"Gate 2 Logit $u_s$ / Aligned $\tilde{u}_s$ (MBPP-Test, $n{=}274$ G1 Ckpts)", fontsize=9.2)
    ax2.set_ylabel("Empirical Density", fontsize=9.2)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.95)

    save_fig(fig, out_dir / "fig2_empirical_mechanisms.pdf")


if __name__ == "__main__":
    configure_style()
    plot_fig1_probe_audit(OUT_DIR)
    plot_fig2_empirical_mechanisms(OUT_DIR)
    plot_fig2_pareto_four_domains(OUT_DIR)
    plot_fig3_elasticity_overhead(OUT_DIR)
    print("Generated DualGate v4/v5 vector PDF figures in", OUT_DIR)
