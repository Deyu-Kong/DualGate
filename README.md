# DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing

Official code, evaluation scripts, verified audit reports, and figure-reproduction pipeline for:

> **DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing**
> Deyu Kong, Ping Yu (Nanjing University)

<p align="center">
  <img src="assets/fig1_architecture.png" alt="DualGate Architecture" width="96%"/>
</p>

## Overview

Reasoning LLMs often keep thinking long after their internal answer stabilizes, yet **stability does not imply correctness**, and trial-decoding early exit incurs rollout overhead and recurrent-state rollback in hybrid architectures (e.g., Gated DeltaNet + full-attention backbones such as `Qwen3.5-9B` and sparse-MoE `Qwen4-35B-A3B`).

**DualGate** decouples *when to verify* from *whether to stop* under three strict zero-perturbation invariants:
1. **Gate 1 (Position-Free Redundancy Scheduling):** Monitors 56 lightweight, position-free statistics over sparse full-attention anchor layers and invokes verification only under sustained redundancy ($w=2$ consecutive checkpoints).
2. **Gate 2 (GDN-Bypass Read-Only Active KV Probe):** Routes a single learned probe token strictly through the full-attention anchor layers (`8/32` in `Qwen3.5-9B`; `10/40` with `SharedExpertOnly` bypass in `Qwen4-35B-A3B`) over detached private KV views—skipping all recurrent GDN layers with **exact `0.0` main-path perturbation and zero rollback**.
3. **Trajectory-Max Conformal Calibration (Prop. 1) & Zero-Label U-ADA:** Provides finite-sample marginal trajectory false-stop control ($\le \alpha$) for *any* fixed prefix-causal scheduler, paired with training-free zero-label affine logit alignment (`Frozen-20 U-ADA`) for cross-domain transfer.

<p align="center">
  <img src="assets/fig2_mechanisms.png" alt="Empirical Mechanisms" width="94%"/>
</p>

## Headline Results (`Qwen3.5-9B` & `Qwen4-35B-A3B`)

### 1. End-to-End High-Throughput Serving (`vLLM 0.19.0`, $n=64\times 3=192$, 1×RTX A6000)

| Method (`vLLM 0.19.0`) | GSM8K Acc / Wall / Speedup | MATH-500 Acc / Wall / Speedup | MBPP Pass@1 / Wall / Speedup |
| :--- | :---: | :---: | :---: |
| Full CoT (`vLLM`) | 93.8% / 202.9s / 1.00× | 76.6% / 254.8s / 1.00× | 68.8% / 105.1s / 1.00× |
| DEER 0.95 (Official vLLM) | 95.3% / 351.4s / 0.58× | **82.8%** / 490.6s / 0.52× | 64.1% / 188.6s / 0.56× |
| DEER 0.99 (Official vLLM) | 90.6% / 490.8s / 0.41× | 78.1% / 634.4s / 0.40× | 62.5% / 216.7s / 0.48× |
| **DualGate (vLLM + Probe)** | **98.4%** / 147.1s / **1.38×** (3.34× vs D99) | 81.3% / **182.5s** / **1.40×** (3.48× vs D99) | **70.3%** / 91.9s / 1.14× (2.36× vs D99) |
| **DualGate + MTP ($K=4$)** | 93.8% / **147.0s** / **1.38×** | 81.3% / 187.6s / 1.36× | 68.8% / **88.3s** / **1.19×** |

### 2. Strict Prefix-Causal 256-Grid Evaluation (940 Math Traces + 742 Cross-Domain + 35B MoE)
- **AIME 24/25 (Zero-Shot OOD):** Cuts mean verification calls by **95.3%** (`24.22 → 1.13`) vs. unconditional probing (`OTV*`) on the same verifier and **81.7%** vs. Periodic-1024 (`6.17 → 1.13`), while halving false stops (`2.1%`).
- **Trajectory-Max Conformal ($\alpha=0.05$, OOF-train Gate 1):** Keeps empirical trajectory false stops **$\le 5\%$** across all three math splits (`2.5% / 4.0% / 0.8%`, zero AIME C→W flips).
- **Cross-Domain Transfer:** `Frozen-20 U-ADA` recovers **12.3%–17.6%** code savings (unchanged pass@1) and **32.2%** MMLU-Pro savings (`+2.5 pp`) with **0 target labels**; 59s LoRA adaptation lifts LiveCodeBench-v5 savings to **39.5%** (`33.3%` pass@1, `+2.6 pp`).
- **35B Sparse-MoE (`Qwen4-35B-A3B`):** `SharedExpertOnly` probe bypass cuts single-check latency `48.1 → 34.9 ms`, reduces calls **43%–87%** vs. `OTV*`, and lowers live verification cost **5.4×–32.2×** vs. DEER.

<p align="center">
  <img src="assets/fig3_pareto.png" alt="Strict 256-Grid Pareto Frontier" width="66%"/>
</p>

## Repository Structure

```text
DualGate/
├── src/state_inference/          # Core library (GDN-bypass probe, causal 256-grid, Gate 1 signals, parsing)
│   ├── kv_probe/                 # HybridActiveKVProbe (anchor-layer gated LoRA, exact 0.0 perturbation)
│   ├── thinking/                 # Prefix-causal 256-grid, DualGate controller, symbolic answer grading
│   ├── signals/                  # Position-free drift, KV norm, and cache similarity extractors
│   └── speculative/              # Speculative decoding synergy helpers
├── scripts/
│   ├── dualgate_v4_rigor_audit.py           # Offline TM-Conf, matched-budget, U-ADA, length-stratified audits
│   ├── dualgate_v4_vllm_throughput_bench.py # High-throughput vLLM 0.19.0 + Native MTP serving benchmark
│   ├── dualgate_v4_math_live_timing.py      # Fixed seq_len=1 PyTorch/HF single-stream math control
│   ├── dualgate_v4_mbpp_fence_ab.py         # Fixed seq_len=1 MBPP-15 GDN safety & fence A/B audit
│   ├── dualgate_v2_code_domain_adapt.py     # 59s LoRA code-domain adaptation
│   ├── dualgate_v2_qwen4_*.py               # 35B sparse-MoE (Qwen4-35B-A3B) training, eval & live timing
│   └── plot_figures.py                      # Reproduces paper vector figures directly from reports/
├── reports/                      # Verified JSON audit summaries & 150-root/U-ADA empirical distributions
├── tests/unit/                   # Prefix-causality, zero-perturbation, and controller unit tests
└── assets/                       # README figures
```

## Quick Start

### Installation

```bash
pip install -e ".[dev]"        # CPU-only: unit tests, offline replay & figure reproduction
pip install -e ".[gpu,dev]"    # Full GPU serving & probe training (PyTorch 2.10, Transformers 5.5.3, vLLM 0.19.0)
```

### 1. Run Unit Tests (Prefix-Causality & Zero-Perturbation Invariants)

```bash
pytest -q
```

### 2. Reproduce Paper Figures from Verified Audit Reports (CPU, ~3s)

```bash
python3 scripts/plot_figures.py
```

### 3. Run End-to-End Benchmarks (Requires RTX A6000 / 48 GB GPU)

```bash
# High-throughput vLLM 0.19.0 serving benchmark (GSM8K, MATH-500, MBPP; n=64 each)
python3 scripts/dualgate_v4_vllm_throughput_bench.py --model Qwen/Qwen3.5-9B

# Fixed seq_len=1 HF+SDPA single-stream GDN safety & fence A/B audit
python3 scripts/dualgate_v4_mbpp_fence_ab.py --model Qwen/Qwen3.5-9B

# Complete offline Trajectory-Max, matched-budget, U-ADA, and length-stratified audit
python3 scripts/dualgate_v4_rigor_audit.py
```

> **Note on Hybrid GDN Closure (`seq_len=1`):** Under `transformers==5.5.3`, multi-token suffix injection (`seq_len > 1`) resets Gated DeltaNet recurrent states during cached decoding. Always feed injected closure prefixes (`\n</think>\n...`) one token at a time (`seq_len=1`), as implemented in `scripts/dualgate_v4_math_live_timing.py` and `scripts/dualgate_v4_mbpp_fence_ab.py`.

## Citation

```bibtex
@misc{kong2027dualgate,
  title  = {DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing},
  author = {Kong, Deyu and Yu, Ping},
  year   = {2027}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
