"""Six Controlled Verification Objectives for Wave A Mechanistic Ablation (P2 Core A*).

All 6 losses consume the exact same per-batch list of valid-prefix step logit tensors `trace_logits`
and 1-indexed `first_error_steps` (0 for clean traces):
  - `L1_bce`             : Standard pointwise step BCE (`Shi et al., Nov 2026`).
  - `L2_weighted_bce`    : Batch-balanced positive-weighted BCE (`#54185` finite-sample SGD check).
  - `L3_pooled_step_auc` : Global pairwise AUC ranking over all `(error_step, valid_step)` pairs uniformly.
  - `L4_within_margin`   : Within-solution extremal margin `v_i > smoothmax(z_{i,<e_i}) + margin` (targets T1 only).
  - `L5_cross_err_only`  : Cross-problem erroneous extremal margin `v_i > u_k + margin` (no clean-trace margin).
  - `L6_cross_margin`    : Full Proposed Cross-Problem Extremal Margin (`within + cross_err + cross_clean` + optional distill).
"""

from __future__ import annotations

from typing import List, Optional, Sequence
import torch
import torch.nn.functional as F

ALL_LOSS_TYPES = (
    "balanced",
    "L1_bce",
    "L2_weighted_bce",
    "L3_pooled_step_auc",
    "L4_within_margin",
    "L5_cross_err_only",
    "L6_cross_margin",
)


def _flatten_valid_steps(
    trace_logits: List[torch.Tensor],
    first_error_steps: Sequence[int],
):
    preds: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    for z_vec, e in zip(trace_logits, first_error_steps):
        if e > 0:
            lim = min(e, z_vec.numel())
            valid_z = z_vec[:lim]
            tgt = torch.zeros_like(valid_z)
            if lim == e:
                tgt[e - 1] = 1.0
        else:
            valid_z = z_vec
            tgt = torch.zeros_like(valid_z)
        preds.append(valid_z)
        targets.append(tgt)
    return torch.cat(preds, dim=0), torch.cat(targets, dim=0)


def _smooth_max(vec: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    if vec.numel() == 1:
        return vec[0]
    return tau * torch.logsumexp(vec / tau, dim=0)


def compute_verifier_loss(
    loss_type: str,
    trace_logits: List[torch.Tensor],
    first_error_steps: Sequence[int],
    teacher_written_logits: Optional[List[torch.Tensor]] = None,
    margin: float = 1.0,
    tau_smoothmax: float = 0.15,
    distill_weight: float = 0.3,
) -> torch.Tensor:
    logits_cat, targets_cat = _flatten_valid_steps(trace_logits, first_error_steps)
    device = logits_cat.device
    dtype = logits_cat.dtype

    base_bce = F.binary_cross_entropy_with_logits(logits_cat, targets_cat)

    if loss_type == "balanced":
        # Equal mass per nonempty valid group, mean of pair losses inside it.
        # Positives at step one still compete with all other groups.
        positives = [z[e-1] for z,e in zip(trace_logits, first_error_steps) if 0 < e <= z.numel()]
        groups = [z if e == 0 else z[:e-1] for z,e in zip(trace_logits, first_error_steps)]
        groups = [g for g in groups if g.numel()]
        loss = 0.1 * base_bce
        if positives and groups:
            v = torch.stack(positives)[:,None]
            loss = loss + torch.stack([F.softplus(margin + g[None,:] - v).mean()
                                       for g in groups]).mean()
        return loss

    if loss_type == "L1_bce":
        return base_bce

    if loss_type == "L2_weighted_bce":
        n_pos = float(targets_cat.sum().item())
        n_neg = float((1.0 - targets_cat).sum().item())
        pw_val = min(20.0, max(1.0, n_neg / max(1.0, n_pos)))
        pw = torch.tensor(pw_val, dtype=dtype, device=device)
        return F.binary_cross_entropy_with_logits(logits_cat, targets_cat, pos_weight=pw)

    if loss_type == "L3_pooled_step_auc":
        pos_z = logits_cat[targets_cat > 0.5]
        neg_z = logits_cat[targets_cat < 0.5]
        if pos_z.numel() == 0 or neg_z.numel() == 0:
            return base_bce
        # Pairwise difference matrix [P, N]
        diffs = pos_z.unsqueeze(1) - neg_z.unsqueeze(0)
        auc_loss = F.softplus(margin - diffs).mean()
        return auc_loss + 0.1 * base_bce

    if loss_type == "L4_within_margin":
        terms: List[torch.Tensor] = []
        for z_vec, e in zip(trace_logits, first_error_steps):
            if 1 < e <= z_vec.numel():
                u_i = _smooth_max(z_vec[: e - 1], tau=tau_smoothmax)
                v_i = z_vec[e - 1]
                terms.append(F.softplus(margin - (v_i - u_i)))
        if not terms:
            return base_bce
        return torch.stack(terms).mean() + 0.2 * base_bce

    if loss_type in ("L5_cross_err_only", "L6_cross_margin"):
        err_v: List[torch.Tensor] = []
        err_u: List[Optional[torch.Tensor]] = []
        clean_u: List[torch.Tensor] = []

        for z_vec, e in zip(trace_logits, first_error_steps):
            if 0 < e <= z_vec.numel():
                err_v.append(z_vec[e - 1])
                err_u.append(_smooth_max(z_vec[: e - 1], tau=tau_smoothmax) if e > 1 else None)
            elif e == 0 and z_vec.numel() > 0:
                clean_u.append(_smooth_max(z_vec, tau=tau_smoothmax))

        pair_terms: List[torch.Tensor] = []
        for i, v_i in enumerate(err_v):
            u_i = err_u[i]
            if u_i is not None:
                pair_terms.append(F.softplus(margin - (v_i - u_i)))
            for k, u_k in enumerate(err_u):
                if i != k and u_k is not None:
                    pair_terms.append(F.softplus(margin - (v_i - u_k)))
            if loss_type == "L6_cross_margin":
                for cm in clean_u:
                    pair_terms.append(F.softplus(margin - (v_i - cm)))

        total = 0.1 * base_bce
        if pair_terms:
            total = total + torch.stack(pair_terms).mean()

        if teacher_written_logits is not None and distill_weight > 0.0:
            distill_terms: List[torch.Tensor] = []
            for z_stu, z_tea, e in zip(trace_logits, teacher_written_logits, first_error_steps):
                lim = min(e if e > 0 else z_stu.numel(), z_stu.numel(), z_tea.numel())
                if lim > 0:
                    distill_terms.append(F.smooth_l1_loss(z_stu[:lim], z_tea[:lim].to(device=device, dtype=dtype)))
            if distill_terms:
                total = total + distill_weight * torch.stack(distill_terms).mean()
        return total

    raise ValueError(f"Unknown loss_type: {loss_type}")
