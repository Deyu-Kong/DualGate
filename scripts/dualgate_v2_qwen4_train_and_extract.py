#!/usr/bin/env python3
"""
DualGate v2 Cross-Scale Experiment (Qwen4-35B-A3B):
Stage 2: Single-Pass Plan-C Feature Extraction + 10-Layer QSA Channel-2 Active KV Probe
         Training (3 seeds, strictly on train/calibration) + Full 6-Split Scoring.

Attaches context-gated Q/K/V LoRA (rank=8, alpha=16.0) ONLY to Qwen4-35B-A3B's
10 explicit full-attention KV anchor layers:
  - GPU 0 (cuda:0): layers [3, 7, 11, 15, 19]
  - GPU 1 (cuda:1): layers [23, 27, 31, 35, 39]
Leaves all 30 Gated DeltaNet layers, 40 MoE blocks, and 40.96 GB CPU PLE 100% frozen.

Outputs exact `dualgate_v2_eval_6families.py`-compatible files:
  - {split}_causal_features.jsonl (Plan-C 70-dim features + 3-seed Ch2 logits)
  - {split}_deep_hidden.pt (L39 post-mixer hidden states for LYNX baseline)
  - seed_{42,43,44}_probe.pt checkpoints + bit-exact zero-perturbation audit + verify latency
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import qwen4_turbo_engine as eng
import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
from state_inference.thinking.causal_grid import compute_plan_c_kv_signals_from_kv

FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
GPU0_ANCHORS = [3, 7, 11, 15, 19]
GPU1_ANCHORS = [23, 27, 31, 35, 39]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--rollout-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-rollouts")
    p.add_argument("--probe-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-causal-probe")
    p.add_argument("--output-dir", default="results/runs/dualgate-v2/qwen4-35b-a3b-features-ch2")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--test-splits", nargs="+", default=["test_gsm8k", "test_math500", "test_aime", "livecodebench_v5"])
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def differentiable_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Exact differentiable PyTorch MoE forward when autograd is enabled (tiny M <= 16)."""
    if not torch.is_grad_enabled():
        return eng.triton_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    N, H = hidden_states.shape
    K = top_k_index.shape[1]
    flat_idx = top_k_index.reshape(-1)
    w_gu = self.gate_up_proj[flat_idx]
    x = hidden_states.unsqueeze(1).expand(-1, K, -1).reshape(N * K, 1, H)
    gu = torch.bmm(x, w_gu.transpose(1, 2)).squeeze(1)
    gate, up = gu.chunk(2, dim=-1)
    act = (F.silu(gate) * up).unsqueeze(1)
    w_dn = self.down_proj[flat_idx]
    out = torch.bmm(act, w_dn.transpose(1, 2)).squeeze(1)
    return (out.view(N, K, H) * top_k_weights.unsqueeze(-1)).sum(dim=1).to(hidden_states.dtype)


class GatedLoRALinear(nn.Module):
    """Frozen linear projection plus context-gated low-rank branch (alpha / r * B A x)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, gate: ContextVar[bool]):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.gate = gate
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.gate.get():
            delta = (x.float() @ self.lora_a.T) @ self.lora_b.T
            out = out + (delta * self.scaling).to(out.dtype)
        return out


class Qwen4HybridActiveKVProbe(nn.Module):
    """Dual-GPU Channel-2 bypass active KV probe over Qwen4's 10 full-attention anchor layers."""

    def __init__(self, model: nn.Module, *, rank: int = 8, alpha: float = 16.0, head_dims=(128, 64)):
        super().__init__()
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()
        self.lm = model.model.language_model
        self.cfg = self.lm.config
        self.layers = self.lm.layers
        self.full_attn_layers = list(FULL_ATTN_LAYERS)
        self.rank = rank
        self.alpha = float(alpha)

        self._gate: ContextVar[bool] = ContextVar("qwen4_ch2_probe_gate", default=False)
        self._lora_modules: list[GatedLoRALinear] = []
        for l_idx in self.full_attn_layers:
            attn = self.layers[l_idx].self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                base_proj = getattr(attn, proj_name)
                wrapped = GatedLoRALinear(base_proj, rank=rank, alpha=alpha, gate=self._gate)
                setattr(attn, proj_name, wrapped)
                self._lora_modules.append(wrapped)

        H = int(self.cfg.hidden_size)
        self.init_std = float(getattr(self.cfg, "initializer_range", 0.02))
        self.probe_embedding = nn.Parameter(torch.empty(H, device="cuda:0", dtype=torch.float32))
        self.head = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, head_dims[0]),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(head_dims[0], head_dims[1]),
            nn.SiLU(),
            nn.Linear(head_dims[1], 1),
        ).to(device="cuda:1", dtype=torch.float32)
        self.reset_trainable(seed=42)

    def reset_trainable(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            self.probe_embedding.normal_(std=self.init_std)
            for m in self._lora_modules:
                m.reset_parameters()
            for mod in self.head.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_uniform_(mod.weight)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.ones_(mod.weight)
                    nn.init.zeros_(mod.bias)

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = [self.probe_embedding]
        for m in self._lora_modules:
            params.extend([m.lora_a, m.lora_b])
        params.extend(list(self.head.parameters()))
        return params

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        state = {"probe_embedding": self.probe_embedding.detach().cpu().clone()}
        for i, m in enumerate(self._lora_modules):
            state[f"lora.{i}.a"] = m.lora_a.detach().cpu().clone()
            state[f"lora.{i}.b"] = m.lora_b.detach().cpu().clone()
        for k, v in self.head.state_dict().items():
            state[f"head.{k}"] = v.detach().cpu().clone()
        return state

    def load_state_dict_trainable(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.probe_embedding.copy_(state["probe_embedding"].to(self.probe_embedding.device))
            for i, m in enumerate(self._lora_modules):
                m.lora_a.copy_(state[f"lora.{i}.a"].to(m.lora_a.device))
                m.lora_b.copy_(state[f"lora.{i}.b"].to(m.lora_b.device))
            head_sd = {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
            self.head.load_state_dict(head_sd, strict=True)

    @contextmanager
    def _verification_context(self):
        tok = self._gate.set(True)
        try:
            yield
        finally:
            self._gate.reset(tok)

    def _run_anchor_layer(
        self,
        l_idx: int,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_frozen: torch.Tensor,
        v_frozen: torch.Tensor,
        allowed_mask: torch.Tensor,
    ) -> torch.Tensor:
        """One full-attention anchor layer querying read-only frozen K/V + own probe K/V."""
        lyr = self.layers[l_idx]
        x, hyper_input, inj_w = lyr.attn_hyper_connection(hidden)

        attn = lyr.self_attn
        input_shape = x.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        q, gate = torch.chunk(attn.q_proj(x).view(*input_shape, -1, attn.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        q = attn.q_norm(q.view(hidden_shape)).transpose(1, 2)
        k_own = attn.k_norm(attn.k_proj(x).view(hidden_shape)).transpose(1, 2)
        v_own = attn.v_proj(x).view(hidden_shape).transpose(1, 2)
        q, k_own = q4m.apply_rotary_pos_emb(q, k_own, cos, sin)

        # Concatenate read-only frozen prefix KV + own probe KV (never mutates frozen KV!)
        k_all = torch.cat([k_frozen, k_own], dim=2)
        v_all = torch.cat([v_frozen, v_own], dim=2)

        attn_out = F.scaled_dot_product_attention(
            q, k_all, v_all,
            attn_mask=allowed_mask,
            is_causal=False,
            scale=attn.scaling,
            enable_gqa=True,
        ).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_out = attn.o_proj(attn_out * torch.sigmoid(gate))

        hidden = hyper_input + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        x, hyper_input, inj_w = lyr.mlp_hyper_connection(hidden)
        x = lyr.mlp(x)
        hidden = hyper_input + (x.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        return hidden

    def forward_from_kv(
        self,
        kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
        seq_len: int,
        prefix_lengths: Sequence[int] | torch.Tensor,
    ) -> torch.Tensor:
        """Query frozen 10-layer full-attention K/V caches at M checkpoints in parallel; returns [M] logits on cuda:1."""
        dtype = torch.bfloat16
        if isinstance(prefix_lengths, torch.Tensor):
            pos0 = prefix_lengths.to(device="cuda:0", dtype=torch.long).reshape(-1)
        else:
            pos0 = torch.tensor([int(p) for p in prefix_lengths], device="cuda:0", dtype=torch.long)

        M = pos0.shape[0]
        # 4-stream hyper-connection init on cuda:0
        p_emb = self.probe_embedding.to(dtype).view(1, 1, -1).expand(1, M, -1)
        hidden = p_emb.repeat(1, 1, self.cfg.hc_count).contiguous()  # [1, M, 8192]

        pos_ids_3d = pos0.view(1, 1, M).expand(3, 1, M)
        cos0, sin0 = self.lm.rotary_emb(p_emb, pos_ids_3d)

        # Causal bool mask [1, 1, M, seq_len + M]: probe m sees cached [0..p_m-1] + own key (seq_len + m)
        cached_idx = torch.arange(seq_len, device="cuda:0").unsqueeze(0)  # [1, T]
        allowed_cached = cached_idx < pos0.unsqueeze(1)  # [M, T]
        allowed_own = torch.eye(M, device="cuda:0", dtype=torch.bool)
        mask0 = torch.cat([allowed_cached, allowed_own], dim=-1).unsqueeze(0).unsqueeze(0)  # [1, 1, M, T+M]

        with self._verification_context():
            for l_idx in GPU0_ANCHORS:
                kf, vf = kv_by_layer[l_idx]
                if kf.device.type != "cuda" or kf.device.index != 0:
                    kf = kf.to("cuda:0", non_blocking=True)
                    vf = vf.to("cuda:0", non_blocking=True)
                hidden = self._run_anchor_layer(l_idx, hidden, cos0, sin0, kf, vf, mask0)

            # Differentiable cross-GPU hop (16 KB * M)
            hidden = hidden.to("cuda:1")
            cos1 = cos0.to("cuda:1", non_blocking=True)
            sin1 = sin0.to("cuda:1", non_blocking=True)
            mask1 = mask0.to("cuda:1", non_blocking=True)

            for l_idx in GPU1_ANCHORS:
                kf, vf = kv_by_layer[l_idx]
                if kf.device.type != "cuda" or kf.device.index != 1:
                    kf = kf.to("cuda:1", non_blocking=True)
                    vf = vf.to("cuda:1", non_blocking=True)
                hidden = self._run_anchor_layer(l_idx, hidden, cos1, sin1, kf, vf, mask1)

            mixed = self.lm.hyper_connection_mixer(hidden)  # [1, M, 2048]
            return self.head(mixed[0].float()).squeeze(-1)  # [M] on cuda:1


@torch.no_grad()
def extract_single_trace(
    model: nn.Module,
    tr: dict,
    causal_rec: dict,
    max_seq_len: int,
    *,
    keep_kv_cpu: bool = False,
) -> dict[str, Any] | None:
    """
    Single frozen forward pass (`gate == False`) over `prompt_ids + thinking_ids`:
      - Extracts 70-dim Plan-C Channel-1 features across all 10 QSA anchor layers
      - Extracts deepest anchor L39 post-mixer hidden states (float16) for LYNX
      - Returns detached 10-layer frozen K/V (either on GPU or copied to CPU RAM)
    """
    cks = causal_rec.get("checkpoints") or []
    if not cks:
        return None

    p_ids = tr["prompt_token_ids"]
    th_ids = tr["thinking_token_ids"]
    full_ids = p_ids + th_ids
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
    prompt_len = len(p_ids)
    seq_len = len(full_ids)

    valid_cks = [c for c in cks if 1 <= prompt_len + int(c["thinking_token_pos"]) <= seq_len]
    if not valid_cks:
        return None

    valid_union_think = [int(c["thinking_token_pos"]) for c in valid_cks]
    valid_union_abs = [prompt_len + p - 1 for p in valid_union_think]
    valid_union_pref = [prompt_len + p for p in valid_union_think]
    valid_grid_local_idx = [i for i, c in enumerate(valid_cks) if c.get("is_grid_256")]
    valid_grid_abs = [valid_union_abs[i] for i in valid_grid_local_idx]

    lm = model.model.language_model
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
                    c = F.cosine_similarity(seg_means[k].unsqueeze(0), seg_means[k - 1].unsqueeze(0), dim=-1, eps=1e-9)
                    s_drifts.append(float(1.0 - c.clamp(-1.0, 1.0).item()))
                layer_step_drift[l_idx] = s_drifts
            if l_idx == 39:
                u_idx = torch.tensor(valid_union_abs, dtype=torch.long, device=h_out.device)
                h_sel = h_out[:, u_idx, :]  # [1, M, 8192] on cuda:1
                mixed = lm.hyper_connection_mixer(h_sel)  # [1, M, 2048]
                deep_hidden_buf.append(mixed[0].to(torch.float16).cpu())
        return hook

    hooks = [lm.layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in FULL_ATTN_LAYERS]
    inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
    try:
        out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
        hf_cache = out.past_key_values
    finally:
        for h in hooks:
            h.remove()

    kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kv_stats_by_layer: dict[int, list[dict[str, float]]] = {}
    for l_idx in FULL_ATTN_LAYERS:
        k_t = hf_cache.layers[l_idx].keys.detach()
        v_t = hf_cache.layers[l_idx].values.detach()
        if valid_grid_abs:
            kv_stats_by_layer[l_idx] = compute_plan_c_kv_signals_from_kv(k_t, v_t, valid_grid_abs)
        if keep_kv_cpu:
            kv_by_layer[l_idx] = (k_t.cpu(), v_t.cpu())
        else:
            kv_by_layer[l_idx] = (k_t, v_t)

    del out, hf_cache, inp

    # Build per-checkpoint feature dicts (without Ch2 logits yet)
    grid_pos_to_gi = {valid_union_think[i]: gi for gi, i in enumerate(valid_grid_local_idx)}
    feat_rows = []
    for ci, c in enumerate(valid_cks):
        pos = int(c["thinking_token_pos"])
        row: dict[str, Any] = {
            "sample_id": tr["sample_id"],
            "root_id": tr["root_id"],
            "trace_idx": tr.get("trace_idx", 0),
            "thinking_token_pos": pos,
            "is_grid_256": bool(c.get("is_grid_256", False)),
            "is_native_refl": bool(c.get("is_native_refl", False)),
            "y_ckpt_corr": int(c["y_ckpt_corr"]),
        }
        if pos in grid_pos_to_gi:
            gi = grid_pos_to_gi[pos]
            for l_idx in FULL_ATTN_LAYERS:
                ks = kv_stats_by_layer[l_idx][gi]
                row[f"L{l_idx}_k_norm_mean"] = round(float(ks["k_norm_mean"]), 6)
                row[f"L{l_idx}_v_norm_mean"] = round(float(ks["v_norm_mean"]), 6)
                row[f"L{l_idx}_k_norm_rel"] = round(float(ks["k_norm_rel"]), 6)
                row[f"L{l_idx}_v_norm_rel"] = round(float(ks["v_norm_rel"]), 6)
                row[f"L{l_idx}_cache_sim_max"] = round(float(ks["cache_sim_max"]), 6)
                row[f"L{l_idx}_depth_drift"] = round(float(layer_depth_drift[l_idx][gi]), 6)
                row[f"L{l_idx}_step_drift"] = round(float(layer_step_drift[l_idx][gi]), 6)
        feat_rows.append(row)

    return {
        "seq_len": seq_len,
        "valid_union_pref": valid_union_pref,
        "y_labels": [int(c["y_ckpt_corr"]) for c in valid_cks],
        "feat_rows": feat_rows,
        "deep_hidden": deep_hidden_buf[0],
        "kv_by_layer": kv_by_layer,
    }


def main() -> None:
    args = parse_args()
    started = datetime.now(timezone.utc).isoformat()
    rollout_dir = REPO_ROOT / args.rollout_dir
    probe_dir = REPO_ROOT / args.probe_dir
    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Qwen4-35B-A3B and bind autograd-safe MoE wrapper
    model, tok = eng.load_qwen4_dual_gpu(args.model)
    q4m.Qwen4MoeTextExperts.forward = differentiable_experts_forward

    # Snapshot pre-LoRA reference logits for strict zero-perturbation audit
    test_inp = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device="cuda:0")
    with torch.no_grad():
        ref_logits_before = model(input_ids=test_inp, use_cache=False).logits.float().cpu()

    probe = Qwen4HybridActiveKVProbe(model, rank=args.rank, alpha=args.alpha)
    print(f"[Qwen4-Stage2] Attached 10-layer QSA Channel-2 Active KV Probe ({probe.trainable_param_count():,} trainable params)", flush=True)

    # ------------------------------------------------------------------
    # Pass 1: Extract & CPU-cache Train (350) + Calibration (150) K/V
    # ------------------------------------------------------------------
    cached_splits: dict[str, list[dict]] = {}
    for sp in ("train", "calibration"):
        t0 = time.perf_counter()
        traces = load_jsonl(rollout_dir / f"{sp}_traces.jsonl")
        causals = load_jsonl(probe_dir / f"{sp}_causal_labels.jsonl")
        c_map = {(c["sample_id"], c.get("trace_idx", 0)): c for c in causals}
        items = []
        n_ck = 0
        for idx, tr in enumerate(traces, 1):
            crec = c_map.get((tr["sample_id"], tr.get("trace_idx", 0)))
            if crec is None:
                continue
            ex = extract_single_trace(model, tr, crec, args.max_seq_len, keep_kv_cpu=True)
            if ex is not None:
                items.append(ex)
                n_ck += len(ex["feat_rows"])
            if idx % 100 == 0 or idx == len(traces):
                print(f"  [Cache {sp}] {idx}/{len(traces)} traces | cached={len(items)} | ckpts={n_ck} | wall={time.perf_counter()-t0:.1f}s", flush=True)
        cached_splits[sp] = items

    # ------------------------------------------------------------------
    # Pass 2: Train 3-Seed Qwen4 Channel-2 Active KV Probe (train -> cal)
    # ------------------------------------------------------------------
    train_items = cached_splits["train"]
    cal_items = cached_splits["calibration"]
    seed_states: dict[int, dict[str, torch.Tensor]] = {}
    train_metrics: dict[str, Any] = {}

    bce = nn.BCEWithLogitsLoss()
    for seed in args.seeds:
        print(f"\n=== Training Qwen4 Channel-2 KV Probe (seed={seed}, epochs={args.epochs}) ===", flush=True)
        probe.reset_trainable(seed)
        rng = random.Random(seed)
        opt = torch.optim.AdamW(probe.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_opt_steps = max(1, (len(train_items) * args.epochs + args.grad_accum - 1) // args.grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=args.lr * 0.1)

        best_cal_loss = float("inf")
        best_cal_auroc = 0.0
        best_state = None
        t_seed0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            probe.head.train()
            order = list(range(len(train_items)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            tr_loss_sum = 0.0
            tr_cnt = 0

            for step_i, idx_t in enumerate(order, 1):
                ex = train_items[idx_t]
                logits = probe.forward_from_kv(ex["kv_by_layer"], ex["seq_len"], ex["valid_union_pref"])
                y = torch.tensor(ex["y_labels"], dtype=torch.float32, device="cuda:1")
                loss = bce(logits, y)
                (loss / args.grad_accum).backward()
                tr_loss_sum += float(loss.item()) * len(ex["y_labels"])
                tr_cnt += len(ex["y_labels"])

                if step_i % args.grad_accum == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(probe.trainable_parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            # Evaluate on untouched calibration split
            probe.head.eval()
            cal_logits_all, cal_y_all = [], []
            cal_loss_sum = 0.0
            with torch.no_grad():
                for ex in cal_items:
                    lg = probe.forward_from_kv(ex["kv_by_layer"], ex["seq_len"], ex["valid_union_pref"])
                    y = torch.tensor(ex["y_labels"], dtype=torch.float32, device="cuda:1")
                    cal_loss_sum += float(bce(lg, y).item()) * len(ex["y_labels"])
                    cal_logits_all.extend(lg.cpu().tolist())
                    cal_y_all.extend(ex["y_labels"])
            cal_loss = cal_loss_sum / max(len(cal_y_all), 1)
            cal_auroc = float(roc_auc_score(cal_y_all, cal_logits_all)) if len(set(cal_y_all)) > 1 else 0.5
            print(
                f"  [seed={seed} ep={ep}/{args.epochs}] train_loss={tr_loss_sum/max(tr_cnt,1):.4f} "
                f"| cal_loss={cal_loss:.4f} | cal_auroc={cal_auroc:.4f} | wall={time.perf_counter()-t_seed0:.1f}s",
                flush=True,
            )
            if cal_loss < best_cal_loss:
                best_cal_loss = cal_loss
                best_cal_auroc = cal_auroc
                best_state = probe.state_dict_trainable()

        assert best_state is not None
        seed_states[seed] = best_state
        torch.save(best_state, out_dir / f"seed_{seed}_probe.pt")
        train_metrics[f"seed_{seed}"] = {
            "best_cal_loss": round(best_cal_loss, 5),
            "best_cal_auroc": round(best_cal_auroc, 4),
            "train_wall_s": round(time.perf_counter() - t_seed0, 1),
        }

    # ------------------------------------------------------------------
    # Audit 1: Bit-Exact Zero-Perturbation Check (gate=False w/ trained LoRA)
    # Audit 2: Single-Checkpoint Channel-2 Verification Latency (ms)
    # ------------------------------------------------------------------
    probe.load_state_dict_trainable(seed_states[args.seeds[0]])
    probe.head.eval()
    with torch.no_grad():
        ref_logits_after = model(input_ids=test_inp, use_cache=False).logits.float().cpu()
        zero_pert_diff = float((ref_logits_before - ref_logits_after).abs().max().item())
        lora_norm = sum(float(m.lora_b.abs().max().item()) for m in probe._lora_modules)
    print(f"\n[Audit] Zero-perturbation max_abs_diff={zero_pert_diff:.8f} (sum_max_lora_b={lora_norm:.4f})", flush=True)

    # Measure real single-checkpoint active probe latency at L=1024
    syn_kv = {
        l: (
            torch.randn(1, 2, 1024, 256, dtype=torch.bfloat16, device="cuda:0" if l < 20 else "cuda:1"),
            torch.randn(1, 2, 1024, 256, dtype=torch.bfloat16, device="cuda:0" if l < 20 else "cuda:1"),
        )
        for l in FULL_ATTN_LAYERS
    }
    with torch.no_grad():
        for _ in range(5):
            _ = probe.forward_from_kv(syn_kv, 1024, [1024])
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        t_v0 = time.perf_counter()
        for _ in range(50):
            _ = probe.forward_from_kv(syn_kv, 1024, [1024])
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        single_verify_ms = (time.perf_counter() - t_v0) * 1000.0 / 50.0
    del syn_kv
    print(f"[Audit] Single-checkpoint 10-layer QSA Channel-2 verify latency (L=1024): {single_verify_ms:.2f} ms", flush=True)

    # ------------------------------------------------------------------
    # Pass 3: Score Train & Cal from CPU cache + Extract & Score all Test splits
    # ------------------------------------------------------------------
    split_summaries: dict[str, Any] = {}

    def save_split_outputs(sp_name: str, rows: list[dict], h_chunks: list[torch.Tensor]):
        feat_path = out_dir / f"{sp_name}_causal_features.jsonl"
        hid_path = out_dir / f"{sp_name}_deep_hidden.pt"
        with feat_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        if h_chunks:
            torch.save(torch.cat(h_chunks, dim=0), hid_path)
        else:
            torch.save(torch.empty((0, int(probe.cfg.hidden_size)), dtype=torch.float16), hid_path)

    for sp in ("train", "calibration"):
        rows_out = []
        h_chunks = []
        row_idx = 0
        with torch.no_grad():
            for ex in cached_splits[sp]:
                per_seed = {}
                for s in args.seeds:
                    probe.load_state_dict_trainable(seed_states[s])
                    per_seed[s] = probe.forward_from_kv(ex["kv_by_layer"], ex["seq_len"], ex["valid_union_pref"]).cpu().tolist()
                h_chunks.append(ex["deep_hidden"])
                for ci, r in enumerate(ex["feat_rows"]):
                    r["hidden_row_idx"] = row_idx
                    row_idx += 1
                    for s in args.seeds:
                        r[f"logit_s{s}"] = round(float(per_seed[s][ci]), 6)
                    rows_out.append(r)
        save_split_outputs(sp, rows_out, h_chunks)
        y_all = [r["y_ckpt_corr"] for r in rows_out]
        l_s42 = [r[f"logit_s{args.seeds[0]}"] for r in rows_out]
        auroc_s42 = float(roc_auc_score(y_all, l_s42)) if len(set(y_all)) > 1 else 0.5
        split_summaries[sp] = {"n_ckpts": len(rows_out), "ch2_s42_auroc": round(auroc_s42, 4)}
        print(f"  [Saved {sp}] ckpts={len(rows_out)} | ch2_s42_auroc={auroc_s42:.4f}", flush=True)

    # Free train/cal CPU KV cache before test splits
    cached_splits.clear()

    for sp in args.test_splits:
        t0 = time.perf_counter()
        traces = load_jsonl(rollout_dir / f"{sp}_traces.jsonl")
        causals = load_jsonl(probe_dir / f"{sp}_causal_labels.jsonl")
        c_map = {(c["sample_id"], c.get("trace_idx", 0)): c for c in causals}
        rows_out = []
        h_chunks = []
        row_idx = 0

        with torch.no_grad():
            for idx, tr in enumerate(traces, 1):
                crec = c_map.get((tr["sample_id"], tr.get("trace_idx", 0)))
                if crec is None:
                    continue
                ex = extract_single_trace(model, tr, crec, args.max_seq_len, keep_kv_cpu=False)
                if ex is None:
                    continue
                per_seed = {}
                for s in args.seeds:
                    probe.load_state_dict_trainable(seed_states[s])
                    per_seed[s] = probe.forward_from_kv(ex["kv_by_layer"], ex["seq_len"], ex["valid_union_pref"]).cpu().tolist()
                h_chunks.append(ex["deep_hidden"])
                for ci, r in enumerate(ex["feat_rows"]):
                    r["hidden_row_idx"] = row_idx
                    row_idx += 1
                    for s in args.seeds:
                        r[f"logit_s{s}"] = round(float(per_seed[s][ci]), 6)
                    rows_out.append(r)
                del ex
                if idx % 100 == 0 or idx == len(traces):
                    print(f"  [Test {sp}] {idx}/{len(traces)} traces | ckpts={len(rows_out)} | wall={time.perf_counter()-t0:.1f}s", flush=True)

        save_split_outputs(sp, rows_out, h_chunks)
        y_all = [r["y_ckpt_corr"] for r in rows_out]
        l_s42 = [r[f"logit_s{args.seeds[0]}"] for r in rows_out]
        l_ens = [sum(r[f"logit_s{s}"] for s in args.seeds) / len(args.seeds) for r in rows_out]
        auroc_s42 = float(roc_auc_score(y_all, l_s42)) if len(set(y_all)) > 1 else 0.5
        auroc_ens = float(roc_auc_score(y_all, l_ens)) if len(set(y_all)) > 1 else 0.5
        split_summaries[sp] = {
            "n_ckpts": len(rows_out),
            "ch2_s42_auroc": round(auroc_s42, 4),
            "ch2_ens_auroc": round(auroc_ens, 4),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"  [Saved {sp}] ckpts={len(rows_out)} | ch2_s42_auroc={auroc_s42:.4f} | ch2_ens_auroc={auroc_ens:.4f}", flush=True)

    manifest = {
        "experiment_id": "qwen4-35b-a3b-stage2-train-and-extract",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "full_attn_layers": FULL_ATTN_LAYERS,
        "trainable_params": probe.trainable_param_count(),
        "zero_perturbation_max_abs_diff": zero_pert_diff,
        "single_verify_ms_L1024": round(single_verify_ms, 2),
        "train_metrics": train_metrics,
        "splits": split_summaries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Qwen4-Stage2] COMPLETE! Manifest saved to {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
