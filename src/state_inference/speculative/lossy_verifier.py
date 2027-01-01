"""Non-invasive vLLM 0.19 Lossy & Dual-Aware Speculative Verification Plugin.

Hooks into in-process `GPUModelRunner` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`,
`async_scheduling=False`) with ZERO permanent edits to vLLM site-packages and
ZERO extra target-model forward passes:
  1. Intercepts `runner.sample_tokens` to capture `sample_hidden_states` and
     `aux_hidden_states` from `runner.execute_model_state` right before `_sample`.
  2. Intercepts `runner.rejection_sampler.forward` to support:
       - `lossless`: exact native vLLM verification (metrics only, bit-exact)
       - `margin`: AdaptiveSpec-style per-step margin rule `p(d_t) / p_max >= tau_m`
       - `margin_budget`: margin rule + cumulative semantic drift budget `D_acc`
         + optional closing-token guard (never suppress Target's `</think>`/EOS)
       - `dual_aware`: lightweight post-encoded hidden-state + statistical probe
         (`c_t` criticality/anti-inflation risk) + drift budget + closing guard
         + optional overthinking early-stop signal
  3. Supports rich per-mismatch telemetry collection (post-encoded hidden states,
     hidden-state jump/cosine, margin, logit gap, entropy, token IDs) for offline
     analysis and probe training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Literal

import numpy as np
import torch


VerifierMode = Literal[
    "lossless",
    "margin",
    "margin_budget",
    "dual_aware",
]


@dataclass
class RequestVerifyState:
    """Per-request scalar & compact summary state maintained across verify rounds."""

    drift_acc: float = 0.0
    total_tokens_emitted: int = 0
    in_thinking: bool = True
    rounds: int = 0
    relaxed_accepts: int = 0
    budget_blocks: int = 0
    close_guard_blocks: int = 0
    entropy_blocks: int = 0
    overthink_blocks: int = 0
    probe_blocks: int = 0
    # Online zero-extra-forward Channel-1 block hidden-state tracker (128-tok blocks)
    block_sum: torch.Tensor | None = None
    block_count: int = 0
    block_summaries: list[torch.Tensor] = field(default_factory=list)
    block_norms: list[float] = field(default_factory=list)
    block_ent_sum: float = 0.0
    block_ent_cnt: int = 0
    block_close_max: float = 0.0
    block_drafts: int = 0
    block_accepts: int = 0
    last_step_drift: float = 1.0
    drift_ema: float = 1.0
    last_cache_smax: float = 0.0
    last_cache_smean: float = 0.0
    overthink_score: float = 0.0
    consec_overthink_blocks: int = 0
    early_stopped: bool = False


@dataclass
class VerifyRuntimeStats:
    total_rounds: int = 0
    total_req_rounds: int = 0
    total_drafts_submitted: int = 0
    total_lossless_accepted: int = 0
    total_relaxed_accepted: int = 0
    total_bonus_or_recovered: int = 0
    total_mismatches_seen: int = 0
    total_budget_blocks: int = 0
    total_close_guard_blocks: int = 0
    total_entropy_blocks: int = 0
    total_overthink_blocks: int = 0
    total_probe_blocks: int = 0
    early_stopped_reqs: int = 0
    plugin_ms_total: float = 0.0

    def summary(self) -> dict[str, Any]:
        rr = max(1, self.total_req_rounds)
        total_acc = self.total_lossless_accepted + self.total_relaxed_accepted
        total_emitted = total_acc + self.total_bonus_or_recovered
        return {
            "engine_steps": self.total_rounds,
            "req_verify_rounds": self.total_req_rounds,
            "drafts_submitted": self.total_drafts_submitted,
            "lossless_accepted": self.total_lossless_accepted,
            "relaxed_accepted": self.total_relaxed_accepted,
            "total_drafts_accepted": total_acc,
            "total_tokens_emitted": total_emitted,
            "draft_accept_rate": round(total_acc / max(1, self.total_drafts_submitted), 4),
            "lossless_accept_rate": round(self.total_lossless_accepted / max(1, self.total_drafts_submitted), 4),
            "relaxed_fraction_of_mismatches": round(
                self.total_relaxed_accepted / max(1, self.total_mismatches_seen), 4
            ),
            "mat_tokens_per_round": round(total_emitted / rr, 4),
            "budget_blocks": self.total_budget_blocks,
            "close_guard_blocks": self.total_close_guard_blocks,
            "entropy_blocks": self.total_entropy_blocks,
            "overthink_blocks": self.total_overthink_blocks,
            "probe_blocks": self.total_probe_blocks,
            "early_stopped_reqs": self.early_stopped_reqs,
            "plugin_ms_total": round(self.plugin_ms_total, 2),
            "plugin_ms_per_step": round(self.plugin_ms_total / max(1, self.total_rounds), 4),
        }


@dataclass
class VerifyProbeModel:
    """Compact linear / 1-hidden-layer MLP risk scorer on post-encoded features.

    Given a feature vector x (stats + post-encoded hidden summary / projection),
    returns risk probability c_t in [0, 1] where HIGHER = more critical/inflating
    (should REJECT the draft mismatch).
    """

    kind: Literal["linear", "mlp"]
    mean: np.ndarray  # [D]
    scale: np.ndarray  # [D]
    w1: np.ndarray  # [D] for linear, or [D, H] for mlp
    b1: np.ndarray  # [1] or [H]
    w2: np.ndarray | None = None  # [H] for mlp
    b2: float = 0.0
    # Optional low-rank / PCA projection matrix for raw hidden states [d_hidden, d_proj]
    hidden_proj: np.ndarray | None = None
    aux_proj: np.ndarray | None = None
    _torch_cache: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    def _ensure_torch(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        if self._torch_cache.get("_device_key") == key:
            return self._torch_cache
        cache: dict[str, Any] = {"_device_key": key}
        cache["mean"] = torch.as_tensor(self.mean, dtype=torch.float32, device=device)
        scale = np.where(self.scale == 0.0, 1.0, self.scale)
        cache["scale"] = torch.as_tensor(scale, dtype=torch.float32, device=device)
        cache["w1"] = torch.as_tensor(self.w1, dtype=torch.float32, device=device)
        cache["b1"] = torch.as_tensor(self.b1, dtype=torch.float32, device=device)
        if self.w2 is not None:
            cache["w2"] = torch.as_tensor(self.w2, dtype=torch.float32, device=device)
        if self.hidden_proj is not None:
            cache["hidden_proj"] = torch.as_tensor(self.hidden_proj, dtype=torch.float32, device=device)
        if self.aux_proj is not None:
            cache["aux_proj"] = torch.as_tensor(self.aux_proj, dtype=torch.float32, device=device)
        self._torch_cache = cache
        return cache

    @torch.no_grad()
    def score_batch(self, x: torch.Tensor) -> torch.Tensor:
        """Score [N, D] float32 tensor -> risk probabilities [N] in [0, 1]."""
        c = self._ensure_torch(x.device)
        xn = (x.float() - c["mean"]) / c["scale"]
        xn = torch.nan_to_num(xn, nan=0.0, posinf=0.0, neginf=0.0)
        if self.kind == "linear":
            z = xn @ c["w1"] + c["b1"].squeeze()
        else:
            h = torch.relu(xn @ c["w1"] + c["b1"])
            z = h @ c["w2"] + float(self.b2)
        return torch.sigmoid(z.clamp(-20.0, 20.0))


def _fast_top32_entropy_and_stats(
    logits_2d: torch.Tensor,
    draft_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-position (p_draft, p_max, margin, logit_gap, norm_entropy, top1_id).

    Operates in float32 directly on GPU with minimal memory overhead.
    """
    logits_f = logits_2d.float()
    vocab_size = logits_f.shape[-1]
    lse = torch.logsumexp(logits_f, dim=-1)  # [N]
    max_logits, top1_ids = logits_f.max(dim=-1)  # [N]
    draft_logits = logits_f.gather(-1, draft_token_ids.long().unsqueeze(-1)).squeeze(-1)  # [N]

    log_p_max = max_logits - lse
    log_p_draft = draft_logits - lse
    p_max = torch.exp(log_p_max).clamp(1e-12, 1.0)
    p_draft = torch.exp(log_p_draft).clamp(0.0, 1.0)
    # AdaptiveSpec margin = p(d_t) / p_max = exp(draft_logit - max_logit)
    logit_gap = (max_logits - draft_logits).clamp(min=0.0)
    margin = torch.exp((-logit_gap).clamp(min=-40.0)).clamp(0.0, 1.0)
    # Mask out -inf draft logits cleanly
    margin = torch.where(torch.isfinite(draft_logits), margin, torch.zeros_like(margin))
    logit_gap = torch.where(torch.isfinite(draft_logits), logit_gap, torch.full_like(logit_gap, 40.0))

    # Fast top-32 exact + uniform tail normalized entropy
    k_top = min(32, vocab_size)
    top_vals, _ = torch.topk(logits_f, k=k_top, dim=-1)
    top_probs = torch.exp((top_vals - lse.unsqueeze(-1)).clamp(min=-40.0))
    top_probs = torch.where(torch.isfinite(top_vals), top_probs, torch.zeros_like(top_probs))
    tail = (1.0 - top_probs.sum(dim=-1)).clamp(min=1e-9)
    ent = -(top_probs.clamp(min=1e-12) * torch.log(top_probs.clamp(min=1e-12))).sum(dim=-1)
    if vocab_size > k_top:
        ent = ent - tail * torch.log((tail / float(vocab_size - k_top)).clamp(min=1e-12))
    norm_ent = (ent / math.log(float(max(2, vocab_size)))).clamp(0.0, 1.0)
    return p_draft, p_max, margin, logit_gap, norm_ent, top1_ids


class LossySpeculativeVerifierPlugin:
    """Non-invasive vLLM 0.19 plugin for AdaptiveSpec / Drift-Budget / Dual-Aware Verification."""

    def __init__(
        self,
        *,
        mode: VerifierMode = "lossless",
        tau_margin: float = 0.30,
        # Anti-mode-collapse & absolute-prob gates
        min_p_draft: float = 0.0,
        min_p_max: float = 0.0,
        max_norm_ent: float = 1.0,
        # Drift budget parameters (used by margin_budget & dual_aware)
        budget_max: float = 3.0,
        budget_decay: float = 0.70,
        drift_alpha: float = 2.0,
        # Online overthinking/redundancy block tracker (Channel 1 zero-extra-forward)
        enable_overthink_gate: bool = False,
        overthink_block_size: int = 128,
        overthink_tau_tighten: float = 0.65,
        # Optional macro early-stop </think> injection driven by online overthinking state
        enable_early_stop_inject: bool = False,
        think_end_token_id: int | None = None,
        early_stop_min_tokens: int = 512,
        early_stop_overthink_tau: float = 0.72,
        early_stop_window: int = 2,
        overthink_linear_model: dict[str, Any] | None = None,
        collect_block_features: bool = False,
        # Closing-token / EOS anti-inflation guard
        close_guard_token_ids: set[int] | None = None,
        close_guard_prob_threshold: float = 0.15,
        # Reflection-token guard (optional soft penalty when target wants stop/period)
        reflection_token_ids: set[int] | None = None,
        # Probe parameters (used by dual_aware)
        probe_model: VerifyProbeModel | None = None,
        tau_crit: float = 0.50,
        # Telemetry collection
        collect_mismatches: bool = False,
        collect_max_rows: int = 5000,
        collect_hidden_vectors: bool = False,
        collect_prefix_tokens: bool = False,
        collect_min_margin: float = 0.0,
        on_mismatch_callback: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.mode: VerifierMode = mode
        self.tau_margin = float(tau_margin)
        self.min_p_draft = float(min_p_draft)
        self.min_p_max = float(min_p_max)
        self.max_norm_ent = float(max_norm_ent)
        self.budget_max = float(budget_max)
        self.budget_decay = float(budget_decay)
        self.drift_alpha = float(drift_alpha)
        self.enable_overthink_gate = bool(enable_overthink_gate)
        self.overthink_block_size = int(overthink_block_size)
        self.overthink_tau_tighten = float(overthink_tau_tighten)
        self.enable_early_stop_inject = bool(enable_early_stop_inject)
        self.think_end_token_id = think_end_token_id
        self.early_stop_min_tokens = int(early_stop_min_tokens)
        self.early_stop_overthink_tau = float(early_stop_overthink_tau)
        self.early_stop_window = int(early_stop_window)
        self.overthink_linear_model = overthink_linear_model
        self.collect_block_features = bool(collect_block_features)
        self.close_guard_token_ids: set[int] = set(close_guard_token_ids or ())
        self.close_guard_prob_threshold = float(close_guard_prob_threshold)
        self.reflection_token_ids: set[int] = set(reflection_token_ids or ())
        self.probe_model = probe_model
        self.tau_crit = float(tau_crit)

        self.collect_mismatches = bool(collect_mismatches)
        self.collect_max_rows = int(collect_max_rows)
        self.collect_hidden_vectors = bool(collect_hidden_vectors)
        self.collect_prefix_tokens = bool(collect_prefix_tokens)
        self.collect_min_margin = float(collect_min_margin)
        self.on_mismatch_callback = on_mismatch_callback

        self.req_states: dict[str, RequestVerifyState] = {}
        self.stats = VerifyRuntimeStats()
        self.mismatch_rows: list[dict[str, Any]] = []
        self.block_rows: list[dict[str, Any]] = []

        self._runner: Any = None
        self._orig_sample_tokens: Any = None
        self._orig_rej_forward: Any = None
        self._ephemeral_hidden: torch.Tensor | None = None
        self._ephemeral_aux_hidden: Any = None

    def configure(
        self,
        *,
        mode: VerifierMode | None = None,
        tau_margin: float | None = None,
        min_p_draft: float | None = None,
        min_p_max: float | None = None,
        max_norm_ent: float | None = None,
        budget_max: float | None = None,
        budget_decay: float | None = None,
        drift_alpha: float | None = None,
        enable_overthink_gate: bool | None = None,
        overthink_tau_tighten: float | None = None,
        enable_early_stop_inject: bool | None = None,
        think_end_token_id: int | None = None,
        early_stop_min_tokens: int | None = None,
        early_stop_overthink_tau: float | None = None,
        early_stop_window: int | None = None,
        overthink_linear_model: dict[str, Any] | None = None,
        clear_overthink_model: bool = False,
        collect_block_features: bool | None = None,
        close_guard_token_ids: set[int] | None = None,
        close_guard_prob_threshold: float | None = None,
        reflection_token_ids: set[int] | None = None,
        probe_model: VerifyProbeModel | None = None,
        tau_crit: float | None = None,
        collect_mismatches: bool | None = None,
        collect_hidden_vectors: bool | None = None,
        collect_prefix_tokens: bool | None = None,
        collect_min_margin: float | None = None,
    ) -> None:
        if mode is not None:
            self.mode = mode
        if tau_margin is not None:
            self.tau_margin = float(tau_margin)
        if min_p_draft is not None:
            self.min_p_draft = float(min_p_draft)
        if min_p_max is not None:
            self.min_p_max = float(min_p_max)
        if max_norm_ent is not None:
            self.max_norm_ent = float(max_norm_ent)
        if budget_max is not None:
            self.budget_max = float(budget_max)
        if budget_decay is not None:
            self.budget_decay = float(budget_decay)
        if drift_alpha is not None:
            self.drift_alpha = float(drift_alpha)
        if enable_overthink_gate is not None:
            self.enable_overthink_gate = bool(enable_overthink_gate)
        if overthink_tau_tighten is not None:
            self.overthink_tau_tighten = float(overthink_tau_tighten)
        if enable_early_stop_inject is not None:
            self.enable_early_stop_inject = bool(enable_early_stop_inject)
        if think_end_token_id is not None:
            self.think_end_token_id = int(think_end_token_id)
        if early_stop_min_tokens is not None:
            self.early_stop_min_tokens = int(early_stop_min_tokens)
        if early_stop_overthink_tau is not None:
            self.early_stop_overthink_tau = float(early_stop_overthink_tau)
        if early_stop_window is not None:
            self.early_stop_window = int(early_stop_window)
        if clear_overthink_model:
            self.overthink_linear_model = None
        if overthink_linear_model is not None:
            self.overthink_linear_model = overthink_linear_model
        if collect_block_features is not None:
            self.collect_block_features = bool(collect_block_features)
        if close_guard_token_ids is not None:
            self.close_guard_token_ids = set(close_guard_token_ids)
        if close_guard_prob_threshold is not None:
            self.close_guard_prob_threshold = float(close_guard_prob_threshold)
        if reflection_token_ids is not None:
            self.reflection_token_ids = set(reflection_token_ids)
        if probe_model is not None:
            self.probe_model = probe_model
        if tau_crit is not None:
            self.tau_crit = float(tau_crit)
        if collect_mismatches is not None:
            self.collect_mismatches = bool(collect_mismatches)
        if collect_hidden_vectors is not None:
            self.collect_hidden_vectors = bool(collect_hidden_vectors)
        if collect_prefix_tokens is not None:
            self.collect_prefix_tokens = bool(collect_prefix_tokens)
        if collect_min_margin is not None:
            self.collect_min_margin = float(collect_min_margin)

    def reset_stats(self) -> None:
        self.req_states.clear()
        self.stats = VerifyRuntimeStats()
        self.mismatch_rows.clear()
        self.block_rows.clear()
        self._ephemeral_hidden = None
        self._ephemeral_aux_hidden = None

    @staticmethod
    def find_model_runner(llm: Any) -> Any:
        engine = getattr(llm, "llm_engine", llm)
        core_client = getattr(engine, "engine_core", None)
        if core_client is None:
            raise RuntimeError("Could not locate engine_core on LLM instance")
        core = getattr(core_client, "engine_core", core_client)
        executor = getattr(core, "model_executor", None)
        if executor is None:
            raise RuntimeError("Could not locate model_executor; set VLLM_ENABLE_V1_MULTIPROCESSING=0")
        worker = getattr(executor, "driver_worker", None)
        if worker is None:
            workers = getattr(executor, "workers", None)
            if workers:
                worker = workers[0]
        if worker is None:
            raise RuntimeError("Could not locate driver_worker")
        if hasattr(worker, "worker"):
            worker = worker.worker
        runner = getattr(worker, "model_runner", None)
        if runner is None:
            raise RuntimeError("Could not locate model_runner on worker")
        return runner

    def attach(self, llm: Any) -> None:
        runner = self.find_model_runner(llm)
        self._runner = runner
        self._orig_sample_tokens = runner.sample_tokens
        self._orig_rej_forward = runner.rejection_sampler.forward
        plugin = self

        def wrapped_sample_tokens(grammar_output: Any):
            st = runner.execute_model_state
            if st is not None and len(st) >= 7:
                # Tuple layout in vLLM 0.19 GPUModelRunner:
                # (scheduler_output, logits, spec_decode_metadata,
                #  spec_decode_common_attn_metadata, hidden_states,
                #  sample_hidden_states, aux_hidden_states, ...)
                plugin._ephemeral_hidden = st[5]  # sample_hidden_states: aligned with logits!
                plugin._ephemeral_aux_hidden = st[6]  # aux_hidden_states (EAGLE-3 low/mid/high)
            else:
                plugin._ephemeral_hidden = None
                plugin._ephemeral_aux_hidden = None
            try:
                return plugin._orig_sample_tokens(grammar_output)
            finally:
                plugin._ephemeral_hidden = None
                plugin._ephemeral_aux_hidden = None

        def wrapped_rej_forward(
            metadata: Any,
            draft_probs: torch.Tensor | None,
            logits: torch.Tensor,
            sampling_metadata: Any,
        ):
            return plugin._rejection_forward(
                runner=runner,
                metadata=metadata,
                draft_probs=draft_probs,
                logits=logits,
                sampling_metadata=sampling_metadata,
            )

        runner.sample_tokens = wrapped_sample_tokens
        runner.rejection_sampler.forward = wrapped_rej_forward

    def detach(self) -> None:
        if self._runner is not None:
            if self._orig_sample_tokens is not None:
                self._runner.sample_tokens = self._orig_sample_tokens
            if self._orig_rej_forward is not None:
                self._runner.rejection_sampler.forward = self._orig_rej_forward
        self._runner = None

    def _compute_hidden_features(
        self,
        metadata: Any,
        sample_hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Extract aligned (h_post, h_jump_l2, h_cos_sim, h_norm) for each draft token.

        For request i with K_i draft tokens at `target_logits_indices[s : s+K_i]`
        and bonus position `bonus_logits_indices[i]`:
          - Pre-encoding hidden state of draft j: `sample_hidden[t_idx[s + j]]`
          - Post-encoding hidden state of draft j:
              `sample_hidden[t_idx[s + j + 1]]` for j < K_i - 1,
              `sample_hidden[b_idx[i]]`          for j == K_i - 1.
        """
        if sample_hidden is None or sample_hidden.ndim != 2:
            return None, None, None, None
        t_idx = metadata.target_logits_indices
        b_idx = metadata.bonus_logits_indices
        num_drafts = metadata.num_draft_tokens
        n_total = int(t_idx.shape[0])
        if n_total == 0:
            return None, None, None, None

        # Build post-encoding index tensor aligned 1-to-1 with target_logits_indices
        post_idx_list: list[int] = []
        t_idx_cpu = t_idx.cpu().tolist()
        b_idx_cpu = b_idx.cpu().tolist()
        offset = 0
        for req_i, k_i in enumerate(num_drafts):
            k_i = int(k_i)
            for j in range(k_i):
                if j + 1 < k_i:
                    post_idx_list.append(t_idx_cpu[offset + j + 1])
                else:
                    post_idx_list.append(b_idx_cpu[req_i])
            offset += k_i

        if len(post_idx_list) != n_total:
            return None, None, None, None

        post_idx = torch.tensor(post_idx_list, dtype=torch.long, device=sample_hidden.device)
        if int(post_idx.max().item()) >= sample_hidden.shape[0] or int(t_idx.max().item()) >= sample_hidden.shape[0]:
            return None, None, None, None

        h_pre = sample_hidden[t_idx].float()
        h_post = sample_hidden[post_idx].float()
        h_pre_norm = h_pre.norm(dim=-1).clamp(min=1e-6)
        h_post_norm = h_post.norm(dim=-1).clamp(min=1e-6)
        h_cos = (h_pre * h_post).sum(dim=-1) / (h_pre_norm * h_post_norm)
        h_jump = (h_post - h_pre).norm(dim=-1) / h_pre_norm  # scale-invariant relative jump
        return h_post, h_jump, h_cos, h_post_norm

    @torch.no_grad()
    def _rejection_forward(
        self,
        *,
        runner: Any,
        metadata: Any,
        draft_probs: torch.Tensor | None,
        logits: torch.Tensor,
        sampling_metadata: Any,
    ) -> Any:
        t0 = time.perf_counter()
        self.stats.total_rounds += 1
        num_drafts_list = [int(k) for k in metadata.num_draft_tokens]
        batch_size = len(num_drafts_list)
        req_ids = list(runner.input_batch.req_ids)
        self.stats.total_req_rounds += batch_size
        self.stats.total_drafts_submitted += sum(num_drafts_list)

        # Pure lossless path (or prefill-only step with 0 draft tokens):
        # invoke exact original forward, only count stats!
        if sum(num_drafts_list) == 0 or (
            self.mode == "lossless"
            and not self.collect_mismatches
            and not self.collect_block_features
            and not self.enable_early_stop_inject
        ):
            out = self._orig_rej_forward(metadata, draft_probs, logits, sampling_metadata)
            if sum(num_drafts_list) > 0:
                sampled = out.sampled_token_ids
                valid_cnts = (sampled != -1).sum(dim=-1).cpu().tolist()
                for i, vc in enumerate(valid_cnts):
                    nd = num_drafts_list[i] if i < len(num_drafts_list) else 0
                    acc = max(0, min(nd, int(vc) - 1))
                    self.stats.total_lossless_accepted += acc
                    self.stats.total_bonus_or_recovered += 1
            else:
                self.stats.total_req_rounds -= batch_size
            self.stats.plugin_ms_total += (time.perf_counter() - t0) * 1000.0
            return out

        # Run native lossless rejection sampler first on a cloned logits slice (since
        # RejectionSampler mutates target_logits in-place only on its indexed copy,
        # calling _orig_rej_forward does not corrupt `logits`, wait — bonus_logits &
        # target_logits are copies made by fancy indexing in RejectionSampler.forward!)
        rs = runner.rejection_sampler
        from dataclasses import replace as dc_replace
        from vllm.v1.outputs import SamplerOutput
        from vllm.v1.sample.rejection_sampler import (
            PLACEHOLDER_TOKEN_ID,
            apply_sampling_constraints,
            generate_uniform_probs,
            rejection_sample,
            sample_recovered_tokens,
        )

        bonus_logits_indices = metadata.bonus_logits_indices
        target_logits_indices = metadata.target_logits_indices

        bonus_logits = logits[bonus_logits_indices]
        bonus_sampler_output = rs.sampler(
            logits=bonus_logits,
            sampling_metadata=dc_replace(sampling_metadata, max_num_logprobs=-1),
            predict_bonus_token=True,
            logprobs_mode_override="processed_logits" if rs.is_processed_logprobs_mode else "raw_logits",
        )
        bonus_token_ids = bonus_sampler_output.sampled_token_ids  # [B, 1]

        raw_target_logits = logits[target_logits_indices].to(torch.float32)
        target_logits = raw_target_logits.clone()
        target_logits = rs.apply_logits_processors(target_logits, sampling_metadata, metadata)
        target_logits = apply_sampling_constraints(target_logits, metadata.cu_num_draft_tokens, sampling_metadata)

        # Compute exact lossless output_token_ids ONLY when needed (lossless telemetry mode).
        # In relaxed modes we compute target_probs / uniform_probs / recovered_ids ONCE below
        # to avoid double 248K-vocab softmax & sample_recovered_tokens overhead!
        draft_ids = metadata.draft_token_ids  # [N]
        if self.mode == "lossless":
            lossless_out = rejection_sample(
                draft_ids,
                metadata.num_draft_tokens,
                metadata.max_spec_len,
                metadata.cu_num_draft_tokens,
                draft_probs,
                target_logits,
                bonus_token_ids,
                sampling_metadata,
            )
            p_draft, p_max, margin, logit_gap, norm_ent, top1_ids = _fast_top32_entropy_and_stats(
                target_logits, draft_ids
            )
            recovered_ids = top1_ids
            uniform_probs = None
        else:
            lossless_out = None
            p_draft, p_max, margin, logit_gap, norm_ent, top1_ids = _fast_top32_entropy_and_stats(
                target_logits, draft_ids
            )
            if sampling_metadata.all_greedy:
                recovered_ids = top1_ids
                uniform_probs = None
            else:
                target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
                uniform_probs = generate_uniform_probs(
                    draft_ids.shape[0],
                    metadata.num_draft_tokens,
                    sampling_metadata.generators,
                    target_logits.device,
                )
                recovered_ids = sample_recovered_tokens(
                    metadata.max_spec_len,
                    metadata.num_draft_tokens,
                    metadata.cu_num_draft_tokens,
                    draft_ids,
                    draft_probs,
                    target_probs,
                    sampling_metadata,
                    target_logits.device,
                )

        # Check closing-token probability mass under Target (for anti-inflation close guard)
        close_prob_mass = None
        if self.close_guard_token_ids:
            close_ids_t = torch.tensor(
                sorted(self.close_guard_token_ids), dtype=torch.long, device=target_logits.device
            )
            valid_close = close_ids_t[close_ids_t < target_logits.shape[-1]]
            if valid_close.numel() > 0:
                lse = torch.logsumexp(target_logits, dim=-1, keepdim=True)
                close_logits = target_logits.index_select(-1, valid_close)
                close_probs = torch.exp((close_logits - lse).clamp(min=-40.0))
                close_probs = torch.where(torch.isfinite(close_logits), close_probs, torch.zeros_like(close_probs))
                close_prob_mass = close_probs.sum(dim=-1)  # [N]

        # Extract post-encoded hidden-state features if needed (probe, overthink gate, early-stop, or telemetry)
        need_hidden = (
            (self.mode == "dual_aware")
            or self.enable_overthink_gate
            or self.enable_early_stop_inject
            or self.collect_mismatches
            or self.collect_block_features
        )
        h_post = h_jump = h_cos = h_norm = None
        if need_hidden:
            h_post, h_jump, h_cos, h_norm = self._compute_hidden_features(metadata, self._ephemeral_hidden)

        # Compute probe criticality risk scores c_t in a single batched GPU op if in dual_aware mode
        crit_scores_cpu: list[float] | None = None
        if self.mode == "dual_aware" and self.probe_model is not None:
            # Expand per-request online overthinking state to token positions
            sd_list: list[float] = []
            sm_list: list[float] = []
            ov_list: list[float] = []
            for req_i, k_i in enumerate(num_drafts_list):
                req_id = req_ids[req_i] if req_i < len(req_ids) else f"req_{req_i}"
                st_i = self.req_states.setdefault(req_id, RequestVerifyState())
                sd_list.extend([st_i.last_step_drift] * k_i)
                sm_list.extend([st_i.last_cache_smax] * k_i)
                ov_list.extend([st_i.overthink_score] * k_i)
            dev = margin.device
            feat_cols = [
                margin.unsqueeze(-1),
                logit_gap.unsqueeze(-1),
                norm_ent.unsqueeze(-1),
                p_draft.unsqueeze(-1),
                p_max.unsqueeze(-1),
            ]
            if h_jump is not None and h_cos is not None and h_norm is not None:
                feat_cols.extend([h_jump.unsqueeze(-1), h_cos.unsqueeze(-1), h_norm.unsqueeze(-1)])
            else:
                zeros = torch.zeros_like(margin).unsqueeze(-1)
                feat_cols.extend([zeros, zeros, zeros])
            if close_prob_mass is not None:
                feat_cols.append(close_prob_mass.unsqueeze(-1))
            else:
                feat_cols.append(torch.zeros_like(margin).unsqueeze(-1))
            feat_cols.extend(
                [
                    torch.tensor(sd_list, dtype=torch.float32, device=dev).unsqueeze(-1),
                    torch.tensor(sm_list, dtype=torch.float32, device=dev).unsqueeze(-1),
                    torch.tensor(ov_list, dtype=torch.float32, device=dev).unsqueeze(-1),
                ]
            )
            if self.probe_model.hidden_proj is not None and h_post is not None:
                c = self.probe_model._ensure_torch(h_post.device)
                feat_cols.append(h_post @ c["hidden_proj"])
            x_feat = torch.cat(feat_cols, dim=-1)
            crit_scores_cpu = self.probe_model.score_batch(x_feat).cpu().tolist()

        # Pull compact vectors to CPU for fast per-request prefix scan
        lossless_cpu = lossless_out.cpu().tolist() if lossless_out is not None else None
        draft_cpu = draft_ids.cpu().tolist()
        top1_cpu = top1_ids.cpu().tolist()
        rec_cpu = recovered_ids.cpu().tolist()
        bonus_cpu = bonus_token_ids.squeeze(-1).cpu().tolist()
        if isinstance(bonus_cpu, int):
            bonus_cpu = [bonus_cpu]
        p_draft_cpu = p_draft.cpu().tolist()
        p_max_cpu = p_max.cpu().tolist()
        margin_cpu = margin.cpu().tolist()
        gap_cpu = logit_gap.cpu().tolist()
        ent_cpu = norm_ent.cpu().tolist()
        close_cpu = close_prob_mass.cpu().tolist() if close_prob_mass is not None else None
        h_jump_cpu = h_jump.cpu().tolist() if h_jump is not None else None
        h_cos_cpu = h_cos.cpu().tolist() if h_cos is not None else None
        h_norm_cpu = h_norm.cpu().tolist() if h_norm is not None else None
        unif_cpu = uniform_probs.cpu().tolist() if uniform_probs is not None else None
        is_greedy_list = (
            [True] * batch_size
            if sampling_metadata.all_greedy
            else (sampling_metadata.temperature == 0.0).cpu().tolist()
        )

        # Perform prefix acceptance scan per request
        new_out_rows: list[list[int]] = []
        max_spec = int(metadata.max_spec_len)
        offset = 0
        for req_i, k_i in enumerate(num_drafts_list):
            req_id = req_ids[req_i] if req_i < len(req_ids) else f"req_{req_i}"
            st = self.req_states.setdefault(req_id, RequestVerifyState())
            st.rounds += 1

            # Optional macro early-stop </think> injection (works for BOTH lossless and relaxed modes!)
            if (
                self.enable_early_stop_inject
                and self.think_end_token_id is not None
                and st.in_thinking
                and not st.early_stopped
                and st.total_tokens_emitted >= self.early_stop_min_tokens
                and st.consec_overthink_blocks >= self.early_stop_window
            ):
                row = [int(PLACEHOLDER_TOKEN_ID)] * (max_spec + 1)
                row[0] = int(self.think_end_token_id)
                st.in_thinking = False
                st.early_stopped = True
                self.stats.early_stopped_reqs += 1
                self.stats.total_bonus_or_recovered += 1
                st.total_tokens_emitted += 1
                new_out_rows.append(row)
                offset += k_i
                continue

            if self.mode == "lossless":
                assert lossless_cpu is not None
                ll_row = lossless_cpu[req_i]
                ll_valid = sum(1 for tok in ll_row if int(tok) != int(PLACEHOLDER_TOKEN_ID))
                ll_acc = max(0, min(k_i, ll_valid - 1))
                # Track closing token & online overthinking block state during lossless telemetry collection
                for j_ll in range(ll_acc + 1):
                    if j_ll < len(ll_row) and int(ll_row[j_ll]) in self.close_guard_token_ids:
                        st.in_thinking = False
                if (
                    self.collect_mismatches
                    and ll_acc < k_i
                    and len(self.mismatch_rows) < self.collect_max_rows
                    and margin_cpu[offset + ll_acc] >= self.collect_min_margin
                ):
                    idx = offset + ll_acc
                    pref_ids = None
                    if self.collect_prefix_tokens:
                        ib = runner.input_batch
                        n_prev = int(ib.num_tokens_no_spec[req_i])
                        pref_ids = ib.token_ids_cpu[req_i, :n_prev].tolist() + [
                            int(draft_cpu[offset + j_p]) for j_p in range(ll_acc)
                        ]
                    self._record_mismatch(
                        req_id=req_id,
                        st=st,
                        pos_in_draft=ll_acc,
                        k_i=k_i,
                        idx=idx,
                        draft_tok=draft_cpu[idx],
                        target_tok=top1_cpu[idx],
                        recovered_tok=int(ll_row[ll_acc]),
                        p_draft=p_draft_cpu[idx],
                        p_max=p_max_cpu[idx],
                        margin=margin_cpu[idx],
                        logit_gap=gap_cpu[idx],
                        norm_ent=ent_cpu[idx],
                        close_prob=(close_cpu[idx] if close_cpu is not None else 0.0),
                        h_jump=(h_jump_cpu[idx] if h_jump_cpu is not None else 0.0),
                        h_cos=(h_cos_cpu[idx] if h_cos_cpu is not None else 1.0),
                        h_norm=(h_norm_cpu[idx] if h_norm_cpu is not None else 0.0),
                        h_post=h_post,
                        relaxed_accepted=False,
                        prefix_token_ids=pref_ids,
                    )
                if (self.enable_overthink_gate or self.enable_early_stop_inject or self.collect_block_features) and h_post is not None and k_i > 0:
                    n_h = min(k_i, ll_acc + 1)
                    if n_h > 0:
                        self._update_overthink_block(
                            req_id=req_id,
                            st=st,
                            h_slice=h_post[offset : offset + n_h],
                            ent_vals=ent_cpu[offset : offset + n_h],
                            close_vals=(close_cpu[offset : offset + n_h] if close_cpu is not None else None),
                            n_drafts=k_i,
                            n_accepts=ll_acc,
                            runner=runner,
                            req_i=req_i,
                            acc_toks=[int(ll_row[j_ll]) for j_ll in range(ll_acc + 1)],
                        )
                self.stats.total_lossless_accepted += ll_acc
                self.stats.total_bonus_or_recovered += 1
                if ll_acc < k_i:
                    self.stats.total_mismatches_seen += 1
                st.total_tokens_emitted += ll_acc + 1
                new_out_rows.append(ll_row)
                offset += k_i
                continue

            row = [int(PLACEHOLDER_TOKEN_ID)] * (max_spec + 1)
            accepted_all = True
            for j in range(k_i):
                idx = offset + j
                d_tok = int(draft_cpu[idx])
                t_tok = int(top1_cpu[idx])

                # Evaluate exact standard lossless acceptance criterion at position j
                if is_greedy_list[req_i]:
                    is_lossless_acc = (d_tok == t_tok)
                else:
                    u = unif_cpu[idx] if unif_cpu is not None else 1.0
                    is_lossless_acc = (u <= p_draft_cpu[idx])

                if is_lossless_acc:
                    row[j] = d_tok
                    self.stats.total_lossless_accepted += 1
                    st.drift_acc *= self.budget_decay
                    if d_tok in self.close_guard_token_ids:
                        st.in_thinking = False
                    continue

                # Standard lossless rejected draft token d_tok at position j!
                self.stats.total_mismatches_seen += 1
                m_t = margin_cpu[idx]
                c_prob = close_cpu[idx] if close_cpu is not None else 0.0
                c_risk = crit_scores_cpu[idx] if crit_scores_cpu is not None else 0.0

                allow_relax = False
                blocked_by = None

                # Closing-token anti-inflation guard: NEVER relax-accept a non-closing draft token
                # when Target wants to emit `</think>` / EOS!
                close_guard_hit = (
                    bool(self.close_guard_token_ids)
                    and (d_tok not in self.close_guard_token_ids)
                    and (t_tok in self.close_guard_token_ids or c_prob >= self.close_guard_prob_threshold)
                )
                # Reflection-word guard: if target top-1 is closing/high-prob and draft proposes reflection starter
                refl_guard_hit = (
                    bool(self.reflection_token_ids)
                    and (d_tok in self.reflection_token_ids)
                    and (t_tok not in self.reflection_token_ids)
                )

                # Anti-mode-collapse & absolute-prob gate (prevents greedifying high-entropy branching!)
                pd_t = p_draft_cpu[idx]
                pm_t = p_max_cpu[idx]
                ent_t = ent_cpu[idx]
                eff_min_p_draft = self.min_p_draft
                eff_min_p_max = self.min_p_max
                eff_max_ent = self.max_norm_ent
                eff_budget_max = self.budget_max
                overthink_tightened = False
                if self.enable_overthink_gate and st.in_thinking and st.overthink_score >= self.overthink_tau_tighten:
                    # Model is in low-drift / high-repetition overthinking zone:
                    # tighten relaxation to avoid greedy loop lock-in
                    overthink_tightened = True
                    eff_min_p_draft = max(eff_min_p_draft, 0.65)
                    eff_min_p_max = max(eff_min_p_max, 0.75)
                    eff_max_ent = min(eff_max_ent, 0.04)
                    eff_budget_max = min(eff_budget_max, 1.0)

                ent_guard_hit = (
                    (pd_t < eff_min_p_draft)
                    or (pm_t < eff_min_p_max)
                    or (ent_t > eff_max_ent)
                )

                if self.mode == "margin":
                    allow_relax = (m_t >= self.tau_margin)
                elif self.mode == "margin_budget":
                    if close_guard_hit or refl_guard_hit:
                        blocked_by = "close_guard"
                    elif ent_guard_hit:
                        blocked_by = "overthink" if overthink_tightened else "entropy"
                    elif m_t >= self.tau_margin:
                        delta = -math.log(max(m_t, 1e-4))
                        if st.drift_acc + delta <= eff_budget_max:
                            allow_relax = True
                            st.drift_acc += delta
                        else:
                            blocked_by = "budget"
                elif self.mode == "dual_aware":
                    if close_guard_hit or refl_guard_hit:
                        blocked_by = "close_guard"
                    elif ent_guard_hit:
                        blocked_by = "overthink" if overthink_tightened else "entropy"
                    elif m_t >= self.tau_margin:
                        if c_risk >= self.tau_crit:
                            blocked_by = "probe"
                        else:
                            delta = -math.log(max(m_t, 1e-4)) * (1.0 + self.drift_alpha * c_risk)
                            if st.drift_acc + delta <= eff_budget_max:
                                allow_relax = True
                                st.drift_acc += delta
                            else:
                                blocked_by = "budget"

                if blocked_by == "close_guard":
                    self.stats.total_close_guard_blocks += 1
                    st.close_guard_blocks += 1
                elif blocked_by == "entropy":
                    self.stats.total_entropy_blocks += 1
                    st.entropy_blocks += 1
                elif blocked_by == "overthink":
                    self.stats.total_overthink_blocks += 1
                    st.overthink_blocks += 1
                elif blocked_by == "budget":
                    self.stats.total_budget_blocks += 1
                    st.budget_blocks += 1
                elif blocked_by == "probe":
                    self.stats.total_probe_blocks += 1
                    st.probe_blocks += 1

                if self.collect_mismatches and len(self.mismatch_rows) < self.collect_max_rows:
                    self._record_mismatch(
                        req_id=req_id,
                        st=st,
                        pos_in_draft=j,
                        k_i=k_i,
                        idx=idx,
                        draft_tok=d_tok,
                        target_tok=t_tok,
                        p_draft=p_draft_cpu[idx],
                        p_max=p_max_cpu[idx],
                        margin=m_t,
                        logit_gap=gap_cpu[idx],
                        norm_ent=ent_cpu[idx],
                        close_prob=c_prob,
                        h_jump=(h_jump_cpu[idx] if h_jump_cpu is not None else 0.0),
                        h_cos=(h_cos_cpu[idx] if h_cos_cpu is not None else 1.0),
                        h_norm=(h_norm_cpu[idx] if h_norm_cpu is not None else 0.0),
                        h_post=h_post,
                        relaxed_accepted=allow_relax,
                        blocked_by=blocked_by,
                    )

                if allow_relax:
                    row[j] = d_tok
                    self.stats.total_relaxed_accepted += 1
                    st.relaxed_accepts += 1
                    if d_tok in self.close_guard_token_ids:
                        st.in_thinking = False
                    continue

                # Reject at position j -> emit recovered token
                rec_tok = int(rec_cpu[idx])
                row[j] = rec_tok
                if rec_tok in self.close_guard_token_ids:
                    st.in_thinking = False
                st.drift_acc *= self.budget_decay
                self.stats.total_bonus_or_recovered += 1
                st.total_tokens_emitted += j + 1
                accepted_all = False
                break

            if accepted_all:
                b_tok = int(bonus_cpu[req_i])
                row[k_i] = b_tok
                if b_tok in self.close_guard_token_ids:
                    st.in_thinking = False
                self.stats.total_bonus_or_recovered += 1
                st.total_tokens_emitted += k_i + 1
                n_emitted_round = k_i + 1
            else:
                n_emitted_round = j + 1

            # Update online zero-extra-forward Channel-1 overthinking block tracker
            if (self.enable_overthink_gate or self.enable_early_stop_inject or self.collect_block_features) and h_post is not None and k_i > 0:
                n_h = min(k_i, n_emitted_round)
                if n_h > 0:
                    self._update_overthink_block(
                        req_id=req_id,
                        st=st,
                        h_slice=h_post[offset : offset + n_h],
                        ent_vals=ent_cpu[offset : offset + n_h],
                        close_vals=(close_cpu[offset : offset + n_h] if close_cpu is not None else None),
                        n_drafts=k_i,
                        n_accepts=max(0, n_emitted_round - 1),
                        runner=runner,
                        req_i=req_i,
                        acc_toks=[int(row[jj]) for jj in range(n_emitted_round)],
                    )

            new_out_rows.append(row)
            offset += k_i

        output_token_ids = torch.tensor(new_out_rows, dtype=torch.int32, device=logits.device)

        logprobs_tensors = None
        if sampling_metadata.max_num_logprobs is not None:
            logprobs_tensors = rs._get_logprobs_tensors(
                sampling_metadata.max_num_logprobs,
                metadata,
                logits,
                target_logits if rs.is_processed_logprobs_mode else raw_target_logits,
                bonus_sampler_output.logprobs_tensors.logprobs,
                output_token_ids,
            )

        self.stats.plugin_ms_total += (time.perf_counter() - t0) * 1000.0
        return SamplerOutput(
            sampled_token_ids=output_token_ids,
            logprobs_tensors=logprobs_tensors,
        )

    def _record_mismatch(
        self,
        *,
        req_id: str,
        st: RequestVerifyState,
        pos_in_draft: int,
        k_i: int,
        idx: int,
        draft_tok: int,
        target_tok: int,
        p_draft: float,
        p_max: float,
        margin: float,
        logit_gap: float,
        norm_ent: float,
        close_prob: float,
        h_jump: float,
        h_cos: float,
        h_norm: float,
        h_post: torch.Tensor | None,
        relaxed_accepted: bool,
        blocked_by: str | None = None,
        recovered_tok: int | None = None,
        prefix_token_ids: list[int] | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "req_id": req_id,
            "round": st.rounds,
            "tokens_emitted_so_far": st.total_tokens_emitted,
            "in_thinking": st.in_thinking,
            "pos_in_draft": pos_in_draft,
            "draft_k": k_i,
            "draft_tok": int(draft_tok),
            "target_tok": int(target_tok),
            "recovered_tok": int(recovered_tok if recovered_tok is not None else target_tok),
            "p_draft": round(float(p_draft), 6),
            "p_max": round(float(p_max), 6),
            "margin": round(float(margin), 6),
            "logit_gap": round(float(logit_gap), 5),
            "norm_ent": round(float(norm_ent), 5),
            "close_prob": round(float(close_prob), 6),
            "h_jump": round(float(h_jump), 5),
            "h_cos": round(float(h_cos), 5),
            "h_norm": round(float(h_norm), 3),
            "step_drift": round(float(st.last_step_drift), 5),
            "cache_smax": round(float(st.last_cache_smax), 5),
            "overthink_score": round(float(st.overthink_score), 5),
            "drift_acc": round(float(st.drift_acc), 4),
            "relaxed_accepted": bool(relaxed_accepted),
            "blocked_by": blocked_by,
        }
        if prefix_token_ids is not None:
            row["prefix_token_ids"] = prefix_token_ids
        if self.collect_hidden_vectors and h_post is not None:
            row["h_post_fp16"] = h_post[idx].half().cpu().numpy()
        self.mismatch_rows.append(row)
        if self.on_mismatch_callback is not None:
            self.on_mismatch_callback(row)

    @torch.no_grad()
    def _update_overthink_block(
        self,
        req_id: str,
        st: RequestVerifyState,
        h_slice: torch.Tensor,
        ent_vals: list[float] | None = None,
        close_vals: list[float] | None = None,
        n_drafts: int = 0,
        n_accepts: int = 0,
        runner: Any = None,
        req_i: int = 0,
        acc_toks: list[int] | None = None,
    ) -> None:
        """Zero-extra-forward online block drift, cache similarity, and overthinking scorer."""
        if not st.in_thinking:
            return
        s = h_slice.sum(dim=0)
        if st.block_sum is None:
            st.block_sum = s.clone()
        else:
            st.block_sum.add_(s)
        st.block_count += int(h_slice.shape[0])
        if ent_vals:
            st.block_ent_sum += float(sum(ent_vals))
            st.block_ent_cnt += len(ent_vals)
        if close_vals:
            cm = float(max(close_vals))
            if cm > st.block_close_max:
                st.block_close_max = cm
        st.block_drafts += int(n_drafts)
        st.block_accepts += int(n_accepts)

        if st.block_count < self.overthink_block_size:
            return

        u = st.block_sum / float(st.block_count)
        u_norm_val = float(u.norm().clamp(min=1e-6).item())
        u_unit = (u / max(u_norm_val, 1e-6)).detach()
        mean_prev_norm = (
            sum(st.block_norms) / float(len(st.block_norms)) if st.block_norms else u_norm_val
        )
        rel_h_norm = u_norm_val / max(mean_prev_norm, 1e-6)
        block_mean_ent = st.block_ent_sum / float(max(1, st.block_ent_cnt))
        block_close_max = st.block_close_max
        block_acc_rate = st.block_accepts / float(max(1, st.block_drafts))

        if st.block_summaries:
            prev_u = st.block_summaries[-1]
            cos_prev = float(torch.dot(u_unit, prev_u).item())
            st.last_step_drift = max(0.0, min(2.0, 1.0 - cos_prev))
            st.drift_ema = 0.4 * st.last_step_drift + 0.6 * st.drift_ema
            if len(st.block_summaries) >= 2:
                hist = torch.stack(st.block_summaries[:-1], dim=0)
                sims = hist @ u_unit
                st.last_cache_smax = float(sims.max().item())
                st.last_cache_smean = float(sims.mean().item())
            else:
                st.last_cache_smax = max(0.0, cos_prev)
                st.last_cache_smean = max(0.0, cos_prev)

            # 8 pure internal-state block features (ZERO position features!)
            feat8 = [
                st.last_step_drift,
                st.last_cache_smax,
                st.last_cache_smean,
                rel_h_norm,
                st.drift_ema,
                block_mean_ent,
                block_close_max,
                block_acc_rate,
            ]
            if self.overthink_linear_model is not None:
                m = self.overthink_linear_model
                x = np.asarray(feat8, dtype=np.float64)
                mean = np.asarray(m["mean"], dtype=np.float64)
                scale = np.where(np.asarray(m["scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(m["scale"], dtype=np.float64))
                coef = np.asarray(m["coef"], dtype=np.float64)
                z = float(np.dot((x - mean) / scale, coef) + float(m["intercept"]))
                z = max(-20.0, min(20.0, z))
                st.overthink_score = 1.0 / (1.0 + math.exp(-z))
            else:
                drift_sig = max(0.0, min(1.0, 1.0 - st.last_step_drift / 0.25))
                sim_sig = max(0.0, min(1.0, (st.last_cache_smax - 0.80) / 0.16))
                st.overthink_score = 0.5 * drift_sig + 0.5 * sim_sig

            if st.overthink_score >= self.early_stop_overthink_tau:
                st.consec_overthink_blocks += 1
            else:
                st.consec_overthink_blocks = 0

            if self.collect_block_features and runner is not None:
                ib = runner.input_batch
                n_prev = int(ib.num_tokens_no_spec[req_i])
                pref_ids = ib.token_ids_cpu[req_i, :n_prev].tolist() + list(acc_toks or ())
                self.block_rows.append(
                    {
                        "req_id": req_id,
                        "block_idx": len(st.block_summaries),
                        "tokens_so_far": st.total_tokens_emitted,
                        "features": [round(float(v), 6) for v in feat8],
                        "prefix_token_ids": pref_ids,
                    }
                )

        st.block_summaries.append(u_unit)
        st.block_norms.append(u_norm_val)
        st.block_sum = None
        st.block_count = 0
        st.block_ent_sum = 0.0
        st.block_ent_cnt = 0
        st.block_close_max = 0.0
        st.block_drafts = 0
        st.block_accepts = 0
