"""Exact P1 evaluation metrics, 3-tier error decomposition, @SolF1 plateau fitting, and cluster bootstrap.

Implements Equation (1) and Appendix D of P1 (`current-paper/P1.pdf`):
  For each erroneous solution i with 1-indexed first-error step e_i in {1, ..., m_i}
  and continuous step error log-odds z_{i,1}, ..., z_{i,m_i}:
    - u_i = max_{j < e_i} z_{i,j}  (or -inf when e_i == 1)
    - v_i = z_{i, e_i}
    - Feasible iff v_i > u_i, with valid threshold interval [u_i, v_i) under rule (flag first j with z_j > t).
    - 100% = Exact(t) + T1 + T2 + T3, where:
        Feas  = mean_i I[v_i > u_i]
        T1    = 100% - Feas                     (within-solution misordering)
        BestG = max_{t in R} Exact(t)
        T2    = Feas - BestG                    (cross-solution threshold dispersion)
        T3(t) = BestG - Exact(t)                (threshold-choice & calibration loss)
        T2_over_Feas = T2 / Feas if Feas > 0 else 0.0
    - CleanAcc(t) = mean_{m in Clean} I[max_j z_{m,j} <= t]
    - SolF1(t)    = 2 * Exact(t) * CleanAcc(t) / (Exact(t) + CleanAcc(t))
    - @SolF1 threshold selection on dev: midpoint of the widest optimal plateau maximizing SolF1(t).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, asdict
import math
import random
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class SolutionTrace:
    """Standardized step-scored solution trace used across Pilot 1 and Pilot 2."""

    solution_id: str
    problem_id: str
    step_scores: List[float]  # z_j = log P(WRONG) - log P(CORRECT) for j = 1..m
    first_error_step: int     # 1-indexed first error step (1..m), or 0 if clean solution
    slice_name: str = "default"
    metadata: Optional[Dict] = None

    @property
    def is_erroneous(self) -> bool:
        return self.first_error_step > 0


@dataclass
class P1DecompositionResult:
    """Complete P1 + P2 diagnostic metrics (all percentages in [0, 100])."""

    threshold: float
    sol_f1: float
    exact_err_acc: float
    clean_acc: float
    clean_fpr: float
    feas: float
    best_g: float
    best_g_sol_f1_exact: float
    t1_misordering: float
    t2_dispersion: float
    t2_over_feas: float
    t3_total: float
    t3_clean_tradeoff: float
    t3_calibration_shift: float
    step_auroc: float
    n_err: int
    n_clean: int

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def predict_first_error_step(step_scores: Sequence[float], threshold: float) -> int:
    """Sequential stopping rule from P1: return 1-indexed first step j with z_j > t, or 0 if none."""
    for idx, score in enumerate(step_scores, start=1):
        if score > threshold:
            return idx
    return 0


def compute_err_intervals(err_traces: Sequence[SolutionTrace]) -> List[Tuple[float, float]]:
    """Return (u_i, v_i) for each erroneous trace where valid threshold t satisfies u_i <= t < v_i."""
    intervals: List[Tuple[float, float]] = []
    for tr in err_traces:
        e = tr.first_error_step
        if e < 1 or e > len(tr.step_scores):
            raise ValueError(
                f"Invalid first_error_step={e} for trace {tr.solution_id} with {len(tr.step_scores)} steps."
            )
        u_i = max(tr.step_scores[: e - 1]) if e > 1 else -math.inf
        v_i = tr.step_scores[e - 1]
        intervals.append((u_i, v_i))
    return intervals


def _candidate_thresholds(traces: Sequence[SolutionTrace]) -> List[float]:
    """Generate sorted unique midpoints + boundary probes covering every possible rank partition."""
    vals = sorted({float(s) for tr in traces for s in tr.step_scores if math.isfinite(s)})
    if not vals:
        return [0.0]
    span = max(1.0, vals[-1] - vals[0])
    margin = 0.05 * span + 1.0
    cands = [vals[0] - margin]
    for a, b in zip(vals[:-1], vals[1:]):
        cands.append(0.5 * (a + b))
    # Also include exact boundary values because rule is strict z_j > t (so t = u_i is valid when u_i < v_i)
    for v in vals:
        cands.append(v)
    cands.append(vals[-1] + margin)
    return sorted(set(cands))


def exact_and_clean_at_threshold(
    err_intervals: Sequence[Tuple[float, float]],
    clean_max_scores: Sequence[float],
    threshold: float,
) -> Tuple[float, float, float]:
    """Compute (Exact %, CleanAcc %, SolF1 %) at a given scalar cutoff t."""
    if err_intervals:
        exact_hits = sum(1 for (u_i, v_i) in err_intervals if (v_i > u_i and u_i <= threshold < v_i))
        exact_pct = 100.0 * exact_hits / len(err_intervals)
    else:
        exact_pct = 0.0

    if clean_max_scores:
        clean_hits = sum(1 for m_score in clean_max_scores if m_score <= threshold)
        clean_pct = 100.0 * clean_hits / len(clean_max_scores)
    else:
        clean_pct = 100.0

    if exact_pct + clean_pct > 0.0:
        sol_f1 = 2.0 * exact_pct * clean_pct / (exact_pct + clean_pct)
    else:
        sol_f1 = 0.0
    return exact_pct, clean_pct, sol_f1


def fit_sol_f1_threshold(dev_traces: Sequence[SolutionTrace], tol: float = 1e-9) -> float:
    """Fit threshold t on dev traces to maximize @SolF1, taking the midpoint of the widest optimal plateau."""
    err_traces = [tr for tr in dev_traces if tr.is_erroneous]
    clean_traces = [tr for tr in dev_traces if not tr.is_erroneous]
    err_intervals = compute_err_intervals(err_traces)
    clean_max = [max(tr.step_scores) if tr.step_scores else -math.inf for tr in clean_traces]
    feasible = [(u, v) for u, v in err_intervals if v > u]
    starts = sorted(u for u, _ in feasible)
    ends = sorted(v for _, v in feasible)
    clean_max.sort()

    # Build elementary open/closed intervals over sorted finite critical points
    crit = sorted(
        {
            float(x)
            for tr in dev_traces
            for x in tr.step_scores
            if math.isfinite(x)
        }
    )
    if not crit:
        return 0.0

    span = max(1.0, crit[-1] - crit[0])
    pad = max(1.0, 0.1 * span)
    # Segments: (-inf_proxy, c_0], (c_0, c_1], ..., (c_{k-1}, +inf_proxy)
    # Because rule is z > t:
    #   exact condition is u_i <= t < v_i
    #   clean condition is max_clean <= t
    # Over any half-open interval [a, b) between consecutive critical points, both Exact(t) and CleanAcc(t) are constant!
    knots = [crit[0] - pad] + crit + [crit[-1] + pad]
    segments: List[Tuple[float, float, float]] = []  # (left, right, f1)
    best_f1 = -1.0
    for left, right in zip(knots[:-1], knots[1:]):
        if right <= left:
            continue
        mid = 0.5 * (left + right)
        # Strict crossing z > t gives half-open intervals [u, v).
        hits = bisect_right(starts, mid) - bisect_right(ends, mid)
        exact = 100.0 * hits / len(err_intervals) if err_intervals else 0.0
        clean = 100.0 * bisect_right(clean_max, mid) / len(clean_max) if clean_max else 100.0
        f1 = 2.0 * exact * clean / (exact + clean) if exact + clean > 0.0 else 0.0
        segments.append((left, right, f1))
        if f1 > best_f1:
            best_f1 = f1

    # Merge contiguous optimal segments into plateaus
    plateaus: List[Tuple[float, float]] = []
    cur_l: Optional[float] = None
    cur_r: Optional[float] = None
    for left, right, f1 in segments:
        if abs(f1 - best_f1) <= tol:
            if cur_l is None:
                cur_l, cur_r = left, right
            else:
                cur_r = right
        else:
            if cur_l is not None and cur_r is not None:
                plateaus.append((cur_l, cur_r))
                cur_l, cur_r = None, None
    if cur_l is not None and cur_r is not None:
        plateaus.append((cur_l, cur_r))

    if not plateaus:
        return 0.0

    # Prefer bounded interior plateaus if available; otherwise pick widest plateau
    interior = [
        (l, r) for (l, r) in plateaus if (l > knots[0] + 1e-12 and r < knots[-1] - 1e-12)
    ]
    pool = interior if interior else plateaus
    widest_l, widest_r = max(pool, key=lambda lr: (lr[1] - lr[0], -abs(0.5 * (lr[0] + lr[1]))))
    return 0.5 * (widest_l + widest_r)


def compute_best_g(err_intervals: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Compute oracle BestG (% of N_err) and an achieving threshold t* via exact interval sweep."""
    n_err = len(err_intervals)
    if n_err == 0:
        return 0.0, 0.0

    # Each feasible interval [u_i, v_i) adds +1 at u_i and -1 at v_i (with -1 processed BEFORE +1 at ties
    # because [u_i, v_i) is right-open: if v_1 == u_2, t = u_2 is NOT in [u_1, v_1)).
    events: List[Tuple[float, int]] = []
    finite_vals: List[float] = []
    base_active = 0
    for u_i, v_i in err_intervals:
        if v_i <= u_i:
            continue
        if math.isinf(u_i) and u_i < 0:
            base_active += 1
        else:
            events.append((u_i, +1))
            finite_vals.append(u_i)
        if not (math.isinf(v_i) and v_i > 0):
            events.append((v_i, -1))
            finite_vals.append(v_i)

    if base_active == 0 and not events:
        return 0.0, 0.0

    # Sort by coordinate; at identical coordinate process -1 (right-open exit) before +1 (left-closed entry)
    events.sort(key=lambda x: (x[0], x[1]))

    active = base_active
    best_count = active
    best_t = (min(finite_vals) - 1.0) if finite_vals else 0.0

    idx = 0
    m = len(events)
    while idx < m:
        coord = events[idx][0]
        while idx < m and events[idx][0] == coord and events[idx][1] == -1:
            active -= 1
            idx += 1
        while idx < m and events[idx][0] == coord and events[idx][1] == +1:
            active += 1
            idx += 1
        next_coord = events[idx][0] if idx < m else (coord + 1.0)
        probe_t = 0.5 * (coord + next_coord)
        if active > best_count:
            best_count = active
            best_t = probe_t

    return 100.0 * best_count / n_err, best_t


def compute_step_auroc(traces: Sequence[SolutionTrace]) -> float:
    """Compute pooled valid-prefix step AUROC (steps j < e_i and all clean steps as negative=0, step e_i as positive=1).

    Note: Post-error steps j > e_i are excluded following P1 / ProcessBench / PRM800K sequential evaluation
    protocol because their ground-truth validity is confounded by upstream error propagation.
    """
    pos_scores: List[float] = []
    neg_scores: List[float] = []
    for tr in traces:
        if tr.is_erroneous:
            e = tr.first_error_step
            for j in range(e - 1):
                neg_scores.append(tr.step_scores[j])
            pos_scores.append(tr.step_scores[e - 1])
        else:
            neg_scores.extend(tr.step_scores)

    if not pos_scores or not neg_scores:
        return float("nan")

    # Mann-Whitney U statistic with tie handling in O((P+N) log (P+N))
    combined = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    combined.sort(key=lambda x: x[0])
    n_total = len(combined)
    rank_sum_pos = 0.0
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-indexed average rank
        pos_in_tie = sum(1 for k in range(i, j) if combined[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j

    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return 100.0 * u_stat / (n_pos * n_neg)


def evaluate_p1_decomposition(
    test_traces: Sequence[SolutionTrace],
    threshold: float,
) -> P1DecompositionResult:
    """Evaluate exact P1 3-tier decomposition + @SolF1 + Step AUROC on test_traces at dev-selected threshold."""
    err_traces = [tr for tr in test_traces if tr.is_erroneous]
    clean_traces = [tr for tr in test_traces if not tr.is_erroneous]

    err_intervals = compute_err_intervals(err_traces)
    clean_max = [max(tr.step_scores) if tr.step_scores else -math.inf for tr in clean_traces]

    n_err = len(err_traces)
    n_clean = len(clean_traces)

    feas = (100.0 * sum(1 for (u, v) in err_intervals if v > u) / n_err) if n_err > 0 else 0.0
    t1 = (100.0 - feas) if n_err > 0 else 0.0
    best_g, _ = compute_best_g(err_intervals)
    t2 = feas - best_g
    t2_over_feas = (100.0 * t2 / feas) if feas > 0.0 else 0.0

    exact_at_t, clean_at_t, sol_f1_at_t = exact_and_clean_at_threshold(err_intervals, clean_max, threshold)

    # Test-oracle @SolF1 cutoff to split T3 = Clean Trade-Off + Dev-Test Calibration Shift (P1 Appendix D, Table 14)
    t_test_opt = fit_sol_f1_threshold(test_traces) if (n_err > 0 and n_clean > 0) else threshold
    best_g_sol_f1_exact, _, _ = exact_and_clean_at_threshold(err_intervals, clean_max, t_test_opt)

    t3_total = best_g - exact_at_t
    t3_clean_to = best_g - best_g_sol_f1_exact
    t3_cal_err = best_g_sol_f1_exact - exact_at_t

    auroc = compute_step_auroc(test_traces)

    return P1DecompositionResult(
        threshold=threshold,
        sol_f1=sol_f1_at_t,
        exact_err_acc=exact_at_t,
        clean_acc=clean_at_t,
        clean_fpr=100.0 - clean_at_t,
        feas=feas,
        best_g=best_g,
        best_g_sol_f1_exact=best_g_sol_f1_exact,
        t1_misordering=t1,
        t2_dispersion=t2,
        t2_over_feas=t2_over_feas,
        t3_total=t3_total,
        t3_clean_tradeoff=t3_clean_to,
        t3_calibration_shift=t3_cal_err,
        step_auroc=auroc,
        n_err=n_err,
        n_clean=n_clean,
    )


def problem_cluster_bootstrap_ci(
    test_traces: Sequence[SolutionTrace],
    threshold: float,
    dev_traces: Optional[Sequence[SolutionTrace]] = None,
    refit_threshold: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
    additional_metrics: Optional[Callable[[Sequence[SolutionTrace], float], Dict[str, float]]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% percentile bootstrap CIs clustered by problem_id (matching P1's problem-cluster bootstrap)."""
    rng = random.Random(seed)
    by_prob: Dict[str, List[SolutionTrace]] = {}
    for tr in test_traces:
        by_prob.setdefault(tr.problem_id, []).append(tr)
    prob_ids = sorted(by_prob.keys())

    dev_by_prob: Dict[str, List[SolutionTrace]] = {}
    dev_prob_ids: List[str] = []
    if refit_threshold and dev_traces:
        for tr in dev_traces:
            dev_by_prob.setdefault(tr.problem_id, []).append(tr)
        dev_prob_ids = sorted(dev_by_prob.keys())

    keys = [
        "sol_f1", "exact_err_acc", "clean_acc", "clean_fpr", "feas", "best_g",
        "t1_misordering", "t2_dispersion", "t2_over_feas", "t3_total",
        "t3_clean_tradeoff", "t3_calibration_shift", "step_auroc",
    ]
    samples: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        sampled_test: List[SolutionTrace] = []
        for _ in range(len(prob_ids)):
            pid = prob_ids[rng.randrange(len(prob_ids))]
            sampled_test.extend(by_prob[pid])

        t_use = threshold
        if refit_threshold and dev_prob_ids:
            sampled_dev: List[SolutionTrace] = []
            for _ in range(len(dev_prob_ids)):
                dpid = dev_prob_ids[rng.randrange(len(dev_prob_ids))]
                sampled_dev.extend(dev_by_prob[dpid])
            t_use = fit_sol_f1_threshold(sampled_dev)

        res = evaluate_p1_decomposition(sampled_test, t_use).to_dict()
        for k in keys:
            if math.isfinite(res[k]):
                samples[k].append(res[k])
        if additional_metrics is not None:
            for k, value in additional_metrics(sampled_test, t_use).items():
                samples.setdefault(k, []).append(value)

    cis: Dict[str, Tuple[float, float]] = {}
    for k, vals in samples.items():
        if not vals:
            continue
        vals_sorted = sorted(vals)
        lo_idx = max(0, int(0.025 * len(vals_sorted)))
        hi_idx = min(len(vals_sorted) - 1, int(0.975 * len(vals_sorted)))
        cis[k] = (vals_sorted[lo_idx], vals_sorted[hi_idx])
    return cis
