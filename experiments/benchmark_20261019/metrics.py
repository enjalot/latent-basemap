"""Exact streaming scorer and CLI for latent-basemap benchmark 2026-10-19."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

try:
    from .truth import array_sha256, build_truth, file_sha256, save_truth, source_distances
except ImportError:  # direct ``python experiments/.../metrics.py`` invocation
    from truth import array_sha256, build_truth, file_sha256, save_truth, source_distances


PRIMARY_BUDGETS = (15, 250, 2000)
SCALED_FRACTIONS = (0.0001, 0.001, 0.01)


def _canonical_reference_panel(label: str) -> str:
    return {
        "ref-heldout": "ref_heldout_1000000",
        "3x-train-512k": "train_union_proj_3x",
        "ref-train-2m": "ref_train_2m",
        "3x-train-2m": "train_union_proj_3x_2m",
        "ref-train-4m": "ref_train_4m",
        "3x-train-4m": "train_union_proj_3x_4m",
    }.get(label, label)


def _test_panel_training_size(panel: str, fitted_training_rows: int) -> int:
    """Return the registration context size for this reference population."""
    if _canonical_reference_panel(panel) == "ref_heldout_1000000":
        return 0
    return int(fitted_training_rows)


def _registered_reference_roles(panel: str) -> list[str]:
    panel = _canonical_reference_panel(panel)
    return {
        "ref_train_512k": ["train_512k"], "ref-train-512k": ["train_512k"],
        "ref_train_2m": ["train_2m"], "ref_train_4m": ["train_4m"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
        "train_union_proj_3x_2m": ["train_2m", "proj_4m"],
        "train_union_proj_3x_4m": ["train_4m", "proj_8m"],
    }.get(panel, [])


def _map_distance(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """FP64 squared distance: component subtraction, square, then ordered sum."""
    delta = np.asarray(refs, dtype=np.float64) - np.asarray(query, dtype=np.float64)[None, :]
    if delta.shape[1] == 0:
        return np.zeros(len(delta), dtype=np.float64)
    distance = delta[:, 0] * delta[:, 0]
    for dim in range(1, delta.shape[1]):
        distance = distance + delta[:, dim] * delta[:, dim]
    return distance


def _half_up(x: float) -> int:
    """Declared percentage-budget rounding: nearest integer, halves upward."""
    return int(math.floor(x + 0.5))


def _validate_truth(truth, query_ids, ref_ids, k=15):
    nq = len(query_ids)
    offsets = np.asarray(truth["offsets"], dtype=np.int64)
    ids = np.asarray(truth["ids"], dtype=np.int64)
    weights = np.asarray(truth["weights"], dtype=np.float64)
    if offsets.shape != (nq + 1,) or offsets[0] != 0 or offsets[-1] != len(ids):
        raise ValueError("truth CSR offsets do not match queries / IDs")
    if len(ids) != len(weights) or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError("malformed truth CSR arrays")
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("truth weights must be finite and nonnegative")
    for q in range(nq):
        lo, hi = offsets[q:q+2]
        if not np.isclose(weights[lo:hi].sum(), k, rtol=0, atol=1e-10):
            raise ValueError(f"source truth weights for query {q} must sum to full denominator {k}")
    if len(np.unique(ref_ids)) != len(ref_ids):
        raise ValueError("reference stable IDs must be unique")
    if truth.get("query_ids_sha256") != array_sha256(np.asarray(query_ids, dtype=np.int64)):
        raise ValueError("source-truth query IDs/order do not match the scored query role")
    if truth.get("reference_ids_set_sha256") != array_sha256(np.sort(ref_ids)):
        raise ValueError("scored reference IDs are not the exact source-truth reference set")
    return offsets, ids, weights


def score_exact(query_map, reference_map, query_ids, reference_ids, truth,
                budgets=PRIMARY_BUDGETS, eligible_ref_mask=None,
                eligible_offsets=None, eligible_ids=None, query_source=None,
                reference_source=None, source_metric=None, chunk_rows=65536,
                k=15, scaled_fractions=(), rank_result=None,
                comparison_identity=None):
    """Score saved coordinates with exhaustive map-distance rank intervals.

    Truth is fixed against the declared full source reference population. An
    eligibility restriction changes only the map candidate population; all
    excluded source mass remains in the denominator ``k``. Eligibility is
    global by default. Per-query eligible ID CSR is also supported.

    The output rank arrays align one-to-one with the full source-truth CSR;
    excluded truth members have lower rank -1 and tie count 0.
    """
    qm, rm = np.asanyarray(query_map), np.asanyarray(reference_map)
    qi_raw, ri_raw = np.asarray(query_ids), np.asarray(reference_ids)
    if qi_raw.dtype.kind not in "iu" or ri_raw.dtype.kind not in "iu":
        raise TypeError("stable IDs must be integer arrays")
    qi, ri = qi_raw.astype(np.int64, copy=False), ri_raw.astype(np.int64, copy=False)
    if qm.ndim != 2 or rm.ndim != 2 or qm.shape[1] != rm.shape[1]:
        raise ValueError("map coordinates must be 2D with matching dimensions")
    if qi.shape != (len(qm),) or ri.shape != (len(rm),):
        raise ValueError("stable ID arrays must match coordinate row counts")
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if not np.isfinite(qm).all():
        raise ValueError("query map coordinates must be finite")
    for begin in range(0, len(rm), chunk_rows):
        if not np.isfinite(rm[begin:begin + chunk_rows]).all():
            raise ValueError("reference map coordinates must be finite")
    offsets, tids, tw = _validate_truth(truth, qi, ri, k)
    if (eligible_offsets is None) != (eligible_ids is None):
        raise ValueError("eligible_offsets and eligible_ids must be supplied together")
    if eligible_offsets is not None:
        eligible_offsets = np.asarray(eligible_offsets, dtype=np.int64)
        eligible_ids = np.asarray(eligible_ids, dtype=np.int64)
        if eligible_offsets.shape != (len(qm) + 1,) or eligible_offsets[0] != 0 or eligible_offsets[-1] != len(eligible_ids):
            raise ValueError("malformed per-query eligibility CSR")
    if eligible_ref_mask is not None:
        eligible_ref_mask = np.asarray(eligible_ref_mask, dtype=bool)
        if eligible_ref_mask.shape != (len(rm),):
            raise ValueError("eligible_ref_mask must have one bool per reference")
    if (query_source is None) != (reference_source is None):
        raise ValueError("both source arrays are required for distance excess")
    if query_source is not None:
        qs, rs = np.asanyarray(query_source), np.asanyarray(reference_source)
        if len(qs) != len(qm) or len(rs) != len(rm) or qs.shape[1] != rs.shape[1]:
            raise ValueError("source arrays must align with query/reference coordinates")
        if source_metric not in {"cosine", "squared_l2"}:
            raise ValueError("distance excess requires source_metric cosine or squared_l2")
    else:
        qs = rs = None

    # Stable ID lookup allows role order and reference order to differ.
    sorted_order = np.argsort(ri, kind="stable")
    sorted_ids = ri[sorted_order]
    truth_pos = np.searchsorted(sorted_ids, tids)
    if np.any(truth_pos >= len(ri)) or np.any(sorted_ids[np.minimum(truth_pos, max(len(ri)-1, 0))] != tids):
        raise ValueError("every source-truth stable ID must exist in the map reference role")
    truth_pos = sorted_order[truth_pos]

    nquery, nref = len(qm), len(rm)
    fixed_budgets = [int(b) for b in budgets]
    bvalues = fixed_budgets.copy()
    labels = [f"B{b}" for b in bvalues]
    for fraction in scaled_fractions:
        fraction = float(fraction)
        if not (0 < fraction <= 1):
            raise ValueError("scaled fractions must be in (0, 1]")
        bvalues.append(_half_up(nref * fraction))  # nominal count for identity/reporting
        labels.append(f"fraction_{fraction * 100:g}pct")
    if not bvalues or min(bvalues) < 0:
        raise ValueError("budgets must be nonnegative integers")
    # Fractions use the full declared reference population after stable-ID
    # self exclusion. A restricted view clips that B; it does not redefine N.
    actual_budget = np.zeros((nquery, len(bvalues)), dtype=np.int64)
    raw_requested = np.zeros((nquery, len(bvalues)), dtype=np.int64)
    ref_count = np.zeros(nquery, dtype=np.int64)
    full_ref_count = np.zeros(nquery, dtype=np.int64)
    rank_strict = np.full(len(tids), -1, dtype=np.int64)
    rank_ties = np.zeros(len(tids), dtype=np.int64)
    top15_pos = np.full((nquery, min(15, nref)), -1, dtype=np.int64)
    top15_dist = np.full((nquery, min(15, nref)), np.inf, dtype=np.float64)
    if rank_result is not None:
        if rank_result.get("query_ids_sha256") != array_sha256(qi):
            raise ValueError("GPU rank query identity does not match scored query IDs/order")
        if rank_result.get("reference_ids_set_sha256") != array_sha256(np.sort(ri)):
            raise ValueError("GPU rank reference identity does not match scored reference IDs")
        gpu_strict = np.asarray(rank_result["rank_strictly_closer"], dtype=np.int64)
        gpu_ties = np.asarray(rank_result["rank_tie_count"], dtype=np.int64)
        gpu_pos = np.asarray(rank_result["map_top15_reference_positions"], dtype=np.int64)
        gpu_dist = np.asarray(rank_result["map_top15_distance_squared"], dtype=np.float64)
        if gpu_strict.shape != (len(tids),) or gpu_ties.shape != (len(tids),):
            raise ValueError("GPU rank arrays do not align with source-truth CSR")
        if gpu_pos.shape != top15_pos.shape or gpu_dist.shape != top15_dist.shape:
            raise ValueError("GPU map top-15 arrays have invalid shapes")
        if np.any(gpu_ties < 0) or np.any((gpu_strict < 0) != (gpu_ties == 0)):
            raise ValueError("GPU rank strict/tie counts are inconsistent")
        if np.any(gpu_strict[gpu_strict >= 0] + gpu_ties[gpu_strict >= 0] > nref):
            raise ValueError("GPU rank interval exceeds full map reference count")
        if np.any(gpu_pos < -1) or np.any(gpu_pos >= nref):
            raise ValueError("GPU top-15 positions exceed reference role")
        rank_strict[:] = gpu_strict
        rank_ties[:] = gpu_ties
        top15_pos[:] = gpu_pos
        top15_dist[:] = gpu_dist

    for q in range(nquery):
        qlo, qhi = offsets[q:q+2]
        tpos = truth_pos[qlo:qhi]
        tmass = tw[qlo:qhi]
        self_pos = np.searchsorted(sorted_ids, qi[q])
        has_self = self_pos < nref and sorted_ids[min(self_pos, max(nref - 1, 0))] == qi[q]
        self_ref_pos = sorted_order[self_pos] if has_self else -1
        if rank_result is not None:
            eligible_truth = tids[qlo:qhi] != qi[q]
            if eligible_ref_mask is not None:
                eligible_truth &= eligible_ref_mask[tpos]
            if eligible_offsets is not None:
                allowed = eligible_ids[eligible_offsets[q]:eligible_offsets[q+1]]
                eligible_truth &= np.isin(tids[qlo:qhi], np.sort(allowed), assume_unique=False)
            if eligible_ref_mask is None and eligible_offsets is None:
                neligible = nref - int(has_self)
            elif eligible_offsets is not None:
                allowed = eligible_ids[eligible_offsets[q]:eligible_offsets[q+1]]
                positions = np.searchsorted(sorted_ids, allowed)
                present = positions < nref
                present &= sorted_ids[np.minimum(positions, max(nref - 1, 0))] == allowed
                neligible = int(np.count_nonzero(present))
                neligible -= int(has_self and qi[q] in allowed)
            else:
                neligible = int(np.count_nonzero(eligible_ref_mask))
                neligible -= int(has_self and eligible_ref_mask[self_ref_pos])
            ref_count[q] = neligible
            full_ref_count[q] = nref - int(has_self)
            requested = np.asarray(fixed_budgets + [_half_up(full_ref_count[q] * float(f))
                                                    for f in scaled_fractions], dtype=np.int64)
            raw_requested[q] = requested
            actual_budget[q] = np.minimum(requested, neligible)
            if not np.array_equal(rank_strict[qlo:qhi] >= 0, eligible_truth):
                raise ValueError("rank-result eligibility disagrees with scorer eligibility view")
            continue

        if eligible_ref_mask is not None:
            emask = eligible_ref_mask.copy()
        else:
            emask = np.ones(nref, dtype=bool)
        if eligible_offsets is not None:
            allowed = eligible_ids[eligible_offsets[q]:eligible_offsets[q+1]]
            eligible_sorted = np.sort(allowed)
            emask &= np.isin(ri, eligible_sorted, assume_unique=False)
        emask &= ri != qi[q]  # always exclude self by stable identity
        neligible = int(emask.sum())
        ref_count[q] = neligible
        full_neligible = nref - int(has_self)
        full_ref_count[q] = full_neligible
        requested = np.asarray(fixed_budgets + [_half_up(full_neligible * float(f)) for f in scaled_fractions], dtype=np.int64)
        raw_requested[q] = requested
        clipped = np.minimum(requested, neligible)
        actual_budget[q] = clipped
        if rank_result is not None:
            lo, hi = offsets[q:q+2]
            if not np.array_equal(rank_strict[lo:hi] >= 0, emask[tpos]):
                raise ValueError("GPU rank eligibility disagrees with scorer eligibility view")
            continue
        if not neligible:
            continue
        teligible = emask[tpos]
        # Full-truth weights stay in the denominator; this is the coverage.
        coverage = float(tmass[teligible].sum() / k)
        if not teligible.any():
            continue
        ep = tpos[teligible]
        td = _map_distance(qm[q], rm[ep])
        strict = np.zeros(len(ep), dtype=np.int64)
        tied = np.zeros(len(ep), dtype=np.int64)
        keep_n = min(15, neligible)
        best_d = np.empty(0, dtype=np.float64)
        best_p = np.empty(0, dtype=np.int64)
        for begin in range(0, nref, chunk_rows):
            end = min(begin + chunk_rows, nref)
            mask = emask[begin:end]
            if not mask.any():
                continue
            positions = np.arange(begin, end, dtype=np.int64)[mask]
            d = _map_distance(qm[q], rm[begin:end][mask])
            # Bound the temporary comparison matrix even when source truth
            # includes a very large exact tie group.
            truth_tile = max(1, min(len(td), 1_000_000 // max(len(d), 1)))
            for tbegin in range(0, len(td), truth_tile):
                tend = min(tbegin + truth_tile, len(td))
                strict[tbegin:tend] += np.count_nonzero(d[:, None] < td[None, tbegin:tend], axis=0)
                tied[tbegin:tend] += np.count_nonzero(d[:, None] == td[None, tbegin:tend], axis=0)
            if keep_n:
                cand_d = np.concatenate((best_d, d))
                cand_p = np.concatenate((best_p, positions))
                take = min(keep_n, len(cand_d))
                cutoff = np.partition(cand_d, take - 1)[take - 1]
                inner = np.flatnonzero(cand_d < cutoff)
                border = np.flatnonzero(cand_d == cutoff)
                needed = take - len(inner)
                if needed:
                    border = border[np.argsort(ri[cand_p[border]], kind="stable")[:needed]]
                    ix = np.concatenate((inner, border))
                else:
                    ix = inner
                best_d, best_p = cand_d[ix], cand_p[ix]
        if np.any(tied == 0):
            raise AssertionError("an eligible truth member must tie with itself")
        flat_t = np.flatnonzero(teligible) + qlo
        rank_strict[flat_t] = strict
        rank_ties[flat_t] = tied
        if keep_n:
            order = np.lexsort((ri[best_p], best_d))
            top15_pos[q, :keep_n] = best_p[order]
            top15_dist[q, :keep_n] = best_d[order]

    # Fractional expected credit within the exact map-distance boundary tie.
    scores = np.zeros((nquery, len(bvalues)), dtype=np.float64)
    coverage_arr = np.zeros(nquery, dtype=np.float64)
    conditional = np.full((nquery, len(bvalues)), np.nan, dtype=np.float64)
    for q in range(nquery):
        lo, hi = offsets[q:q+2]
        elig = rank_strict[lo:hi] >= 0
        cov = float(tw[lo:hi][elig].sum() / k)
        coverage_arr[q] = cov
        for bi, b in enumerate(actual_budget[q]):
            if not elig.any():
                continue
            g = rank_strict[lo:hi][elig]
            t = rank_ties[lo:hi][elig]
            credit = np.clip((b - g) / t, 0.0, 1.0)
            scores[q, bi] = float(np.dot(tw[lo:hi][elig], credit) / k)
            if cov > 0:
                conditional[q, bi] = scores[q, bi] / cov
    if np.any(scores < -1e-13) or np.any(scores > coverage_arr[:, None] + 1e-12):
        raise AssertionError("recall must lie between zero and eligibility coverage")
    for q in range(nquery):
        order = np.argsort(actual_budget[q], kind="stable")
        if len(bvalues) >= 2 and np.any(np.diff(scores[q, order]) < -1e-12):
            raise AssertionError("recovery must be monotone in budget")

    # Category masses are cumulative differences, so all five components sum
    # to one even when a flat map has full eligibility coverage.
    score_by_budget = {b: scores[:, i] for i, b in enumerate(fixed_budgets)}
    if all(b in score_by_budget for b in PRIMARY_BUDGETS):
        r15, r250, r2000 = (score_by_budget[b] for b in PRIMARY_BUDGETS)
        categories = np.column_stack((r15, r250-r15, r2000-r250,
                                     coverage_arr-r2000, 1-coverage_arr))
    else:
        categories = np.empty((nquery, 0), dtype=np.float64)

    result = {
        "budgets": np.asarray(bvalues, dtype=np.int64),
        "budget_labels": np.asarray(labels, dtype="U64"),
        "scaled_fractions": np.asarray(scaled_fractions, dtype=np.float64),
        "budget_rounding": "scaled requested B=nearest-integer-half-up(fraction*full-reference-count-after-self-exclusion); actual B clipped to eligible view count",
        "requested_budget": raw_requested,
        "actual_budget": actual_budget,
        "eligible_reference_count": ref_count,
        "full_reference_count_after_self_exclusion": full_ref_count,
        "requested_budget_over_full_reference_count": np.divide(raw_requested, np.maximum(full_ref_count[:, None], 1)),
        "actual_budget_over_eligible_reference_count": np.divide(actual_budget, np.maximum(ref_count[:, None], 1)),
        "coverage": coverage_arr,
        "recall": scores,
        "conditional_recall": conditional,
        "excluded_mass": 1.0 - coverage_arr,
        "eligible_but_missed": coverage_arr[:, None] - scores,
        "rank_strictly_closer": rank_strict,
        "rank_tie_count": rank_ties,
        "rank_min_one_based": np.where(rank_strict >= 0, rank_strict + 1, -1),
        "rank_max_one_based": np.where(rank_strict >= 0, rank_strict + rank_ties, -1),
        "truth_offsets": offsets,
        "truth_ids": tids,
        "truth_weights": tw,
        "categories_15_250_2000_beyond_excluded": categories,
        # Kept alongside stable IDs so bounded source diagnostics can gather
        # only returned candidates without reconstructing position identity.
        "map_top15_reference_positions": top15_pos,
        "map_top15_reference_ids": np.where(top15_pos >= 0, ri[np.maximum(top15_pos, 0)], -1),
        "map_top15_distance_squared": top15_dist,
        "metric": "exact-exhaustive-float64-squared-euclidean-on-saved-map-coordinates",
        "map_distance_arithmetic": "FP64 coordinate subtraction; sequential squared-component sum in dimension order",
        "map_rank_backend": rank_result.get("backend") if rank_result is not None else "numpy-cpu-float64-exhaustive",
        "map_tie_policy": "exact-float64-distance-equality; fractional-credit-within-boundary-tie",
        "false_neighbor_panel_tie_policy": "map-top15 diagnostic uses stable-ID order to select among exact cutoff ties",
        "source_truth_metric": truth.get("metric"),
        "source_truth_backend": truth.get("backend", "cpu-numpy-fp32"),
        "source_truth_distance_arithmetic": truth.get("distance_arithmetic"),
        "source_truth_tie_policy": truth.get("tie_policy"),
    }
    if comparison_identity is not None:
        result["comparison_identity"] = dict(comparison_identity)
    if qs is not None:
        # Candidate source excess over the full source truth cutoff; exact
        # source distances use the same declared FP32 convention as truth.
        excess = np.full(top15_pos.shape, np.nan, dtype=np.float64)
        truth_cut = np.asarray(truth["cutoff"], dtype=np.float32)
        for q in range(nquery):
            valid = top15_pos[q] >= 0
            if valid.any():
                d = source_distances(qs[q], rs[top15_pos[q, valid]], source_metric)
                excess[q, valid] = np.maximum(d.astype(np.float64) - float(truth_cut[q]), 0.0)
        result["top15_source_distance_excess"] = excess
    return result


def _jsonable(x: Any):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x).__name__)


def _summary(result, k=15):
    budgets = result["budgets"].tolist()
    labels = result.get("budget_labels", np.asarray([f"B{b}" for b in budgets])).tolist()
    rows = {}
    for j, b in enumerate(budgets):
        vals = result["recall"][:, j]
        cond = result["conditional_recall"][:, j]
        valid = np.isfinite(cond)
        rows[str(labels[j])] = {
            "mean_recall": float(vals.mean()) if len(vals) else None,
            "mean_conditional_recall_query_mean": float(cond[valid].mean()) if valid.any() else None,
            "mean_conditional_recall_mass_weighted": (float(vals.sum() / result["coverage"].sum()) if result["coverage"].sum() > 0 else None),
            "conditional_undefined_queries": int((~valid).sum()),
            "p05_recall": float(np.quantile(vals, .05)) if len(vals) else None,
            "p50_recall": float(np.quantile(vals, .50)) if len(vals) else None,
            "p95_recall": float(np.quantile(vals, .95)) if len(vals) else None,
            "mean_requested_B_over_full_reference_count": float(result["requested_budget_over_full_reference_count"][:, j].mean()) if len(vals) else None,
            "mean_actual_B_over_eligible_reference_count": float(result["actual_budget_over_eligible_reference_count"][:, j].mean()) if len(vals) else None,
        }
    rank = result["rank_strictly_closer"]; ties = result["rank_tie_count"]; w = result["truth_weights"]
    eligible = rank >= 0
    rank_values = rank[eligible]
    rank_weights = w[eligible]
    def weighted_quantile(values, weights, quantile):
        if not len(values) or weights.sum() <= 0: return None
        order = np.argsort(values, kind="stable"); v=values[order]; ww=weights[order]
        ix = np.searchsorted(np.cumsum(ww), quantile * ww.sum(), side="left")
        return int(v[min(ix, len(v)-1)])
    return {
        "queries": len(result["coverage"]),
        "mean_coverage": float(result["coverage"].mean()) if len(result["coverage"]) else None,
        "mean_excluded_mass": float(result["excluded_mass"].mean()) if len(result["excluded_mass"]) else None,
        "queries_with_zero_coverage": int(np.count_nonzero(result["coverage"] == 0)),
        "budgets": rows,
        "rank_interval_summary": {
            "eligible_truth_members": int(eligible.sum()),
            "weighted_rank_q50_strictly_closer": weighted_quantile(rank_values, rank_weights, .5),
            "weighted_rank_q95_strictly_closer": weighted_quantile(rank_values, rank_weights, .95),
            "weighted_rank_q99_strictly_closer": weighted_quantile(rank_values, rank_weights, .99),
            "truth_members_in_map_ties": int(np.count_nonzero(ties[eligible] > 1)),
            "max_map_tie_count": int(ties[eligible].max()) if eligible.any() else 0,
        },
        "category_means_15_250_2000_beyond_excluded": (result["categories_15_250_2000_beyond_excluded"].mean(axis=0).tolist()
                                                         if result["categories_15_250_2000_beyond_excluded"].shape[1] else None),
        "distance_excess_top15": _distance_excess_summary(result.get("top15_source_distance_excess")),
        "invariants": {
            "recall_le_coverage": bool(np.all(result["recall"] <= result["coverage"][:, None] + 1e-12)),
            "loss_decomposition": bool(np.allclose(result["excluded_mass"][:, None] + result["eligible_but_missed"] + result["recall"], 1.0, atol=1e-12, rtol=0)),
            "full_source_truth_denominator": int(k),
        },
    }


def _distance_excess_summary(values):
    if values is None: return None
    x = np.asarray(values); x = x[np.isfinite(x)]
    if not len(x): return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(np.quantile(x, .5)),
            "p95": float(np.quantile(x, .95)), "p99": float(np.quantile(x, .99)),
            "positive_fraction": float(np.mean(x > 0))}


def score_cohorts(result, labels, min_queries=30):
    labels = np.asarray(labels)
    if labels.shape != result["coverage"].shape:
        raise ValueError("one cohort label is required per query")
    raw_labels = [str(value) for value in labels]
    if "__ineligible_lt30__" in raw_labels:
        raise ValueError("merged __ineligible_lt30__ labels are forbidden; pass frozen raw cohort labels")
    output = []
    for label in np.unique(labels):
        label_text = str(label)
        mask = labels == label
        count = int(mask.sum())
        if label_text.strip().lower() in {"", "unknown", "__unknown__", "none", "null", "n/a", "na"}:
            output.append({"cohort": label_text, "queries": count, "status": "unsupported_unknown"})
        elif count < min_queries:
            output.append({"cohort": label_text, "queries": count, "status": "unsupported_minimum_queries"})
            continue
        else:
            output.append({"cohort": label_text, "queries": count, "status": "scored",
                       "mean_coverage": float(result["coverage"][mask].mean()),
                       "mean_recall": result["recall"][mask].mean(axis=0).tolist(),
                       "p05_query_recall": np.quantile(result["recall"][mask], .05, axis=0).tolist()})
    return output


def paired_query_bootstrap(a, b, n_boot=2000, seed=0, groups=None):
    """Paired bootstrap of per-query mean differences; optionally resample groups."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired arrays must be same-length vectors")
    delta = a - b
    rng = np.random.default_rng(seed)
    if groups is None:
        units = np.arange(len(delta)); unit_values = [np.array([i]) for i in units]
    else:
        groups = np.asarray(groups)
        if groups.shape != delta.shape: raise ValueError("group labels must match paired scores")
        units = np.unique(groups); unit_values = [np.flatnonzero(groups == g) for g in units]
    if not len(units): raise ValueError("cannot bootstrap empty query arrays")
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, len(units), len(units))
        ix = np.concatenate([unit_values[j] for j in chosen])
        boots[i] = delta[ix].mean()
    return {"mean_difference": float(delta.mean()), "ci95_percentile": np.quantile(boots, [.025, .975]).tolist(),
            "n_queries": int(len(delta)), "n_resampling_units": int(len(units)), "bootstrap_replicates": int(n_boot),
            "seed": int(seed), "unit": "query" if groups is None else "group"}


def truth_identity_sha256(truth):
    """Content identity for the exact source CSR, independent of map method."""
    arrays = ("offsets", "ids", "weights", "cutoff")
    identity = {key: array_sha256(np.asarray(truth[key])) for key in arrays}
    identity["metric"] = truth.get("metric")
    identity["query_ids_sha256"] = truth.get("query_ids_sha256")
    identity["reference_ids_set_sha256"] = truth.get("reference_ids_set_sha256")
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _open_bound_source_roles(manifest_path, query_role, reference_roles,
                             query_ids, reference_ids, query_prefix_rows=None):
    """Open a verified source store and read query vectors plus role selectors."""
    try:
        from .source_store import open_verified_store
        from .truth_roles import _canonical_metric, _role_arrays, validate_manifest
    except ImportError:  # direct script invocation
        from source_store import open_verified_store
        from truth_roles import _canonical_metric, _role_arrays, validate_manifest
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    validate_manifest(manifest, require_verified=True)
    if not reference_roles or len(set(reference_roles)) != len(reference_roles):
        raise ValueError("source reference roles must be nonempty and unique")
    qrows, qids, qrows_path, qids_path = _role_arrays(path, manifest, query_role)
    qrows, qids = np.asarray(qrows), np.asarray(qids)
    if query_prefix_rows is not None:
        count = int(query_prefix_rows)
        if count <= 0 or count > len(qrows):
            raise ValueError("source query prefix is outside the registered role")
        qrows, qids = qrows[:count], qids[:count]
    if not np.array_equal(qids.astype(np.int64, copy=False), np.asarray(query_ids, dtype=np.int64)):
        raise ValueError("scored query IDs/order do not match the selected source role")
    bound_refs = []
    bound_ref_ids = []
    reference_bindings = []
    for role in reference_roles:
        rows, ids, rows_path, ids_path = _role_arrays(path, manifest, role)
        rows, ids = np.asarray(rows), np.asarray(ids)
        bound_refs.append(rows)
        bound_ref_ids.append(np.asarray(ids, dtype=np.int64))
        reference_bindings.append({"role": role,
                                   "rows_path": str(rows_path),
                                   "rows_sha256": manifest["role_array_sha256"][role],
                                   "ids_path": str(ids_path),
                                   "ids_sha256": manifest["role_id_sha256"][role],
                                   "rows": len(rows)})
    all_rows = np.concatenate(bound_refs).astype(np.int64, copy=False)
    expected_ref_ids = np.concatenate(bound_ref_ids)
    if not np.array_equal(expected_ref_ids, np.asarray(reference_ids, dtype=np.int64)):
        raise ValueError("scored reference IDs/order do not match the selected source roles")
    store = open_verified_store(manifest["source"])
    source_dtype = np.dtype(store.dtype)
    query_vectors = np.empty((len(qrows), int(store.shape[1])), dtype=source_dtype)
    for begin in range(0, len(qrows), 8192):
        end = min(begin + 8192, len(qrows))
        query_vectors[begin:end] = store.read_rows(qrows[begin:end], dtype=source_dtype)
        store.release()
    identity = {"manifest_path": str(path), "manifest_sha256": file_sha256(path),
                "manifest_id": manifest["manifest_id"],
                "source_store_identity": dict(store.identity),
                "query": {"role": query_role, "rows_path": str(qrows_path),
                          "rows_sha256": manifest["role_array_sha256"][query_role],
                          "ids_path": str(qids_path),
                          "ids_sha256": manifest["role_id_sha256"][query_role],
                          "prefix_rows": query_prefix_rows, "rows": len(qrows)},
                "reference_roles": reference_bindings,
                "arithmetic_metric": _canonical_metric(manifest["source"]["metric"]),
                "source_dtype": source_dtype.str,
                "source_shape": list(manifest["source"]["shape"])}
    return store, query_vectors, all_rows, identity


def _top15_source_excess(store, reference_rows, query_vectors, score, cutoff, metric):
    """Read only unique map-top-15 source candidates, then compute exact excess."""
    try:
        from .truth import source_distances
    except ImportError:
        from truth import source_distances

    positions = np.asarray(score["map_top15_reference_positions"], dtype=np.int64)
    valid = positions >= 0
    selected_positions = np.unique(positions[valid])
    selected_vectors = np.empty((len(selected_positions), int(store.shape[1])), dtype=np.dtype(store.dtype))
    selected_rows = np.asarray(reference_rows, dtype=np.int64)[selected_positions]
    for begin in range(0, len(selected_positions), 8192):
        end = min(begin + 8192, len(selected_positions))
        selected_vectors[begin:end] = store.read_rows(selected_rows[begin:end], dtype=store.dtype)
        store.release()
    excess = np.full(positions.shape, np.nan, dtype=np.float64)
    source_cutoff = np.asarray(cutoff, dtype=np.float32)
    for query_index in range(len(positions)):
        keep = valid[query_index]
        if not keep.any():
            continue
        candidate_positions = positions[query_index, keep]
        local = np.searchsorted(selected_positions, candidate_positions)
        distances = source_distances(query_vectors[query_index], selected_vectors[local], metric)
        excess[query_index, keep] = np.maximum(
            distances.astype(np.float64) - float(source_cutoff[query_index]), 0.0)
    return excess, {"unique_reference_positions": int(len(selected_positions)),
                    "maximum_candidate_rows": int(positions.shape[1]),
                    "source_dtype": np.dtype(store.dtype).str,
                    "read_policy": "only unique returned map-top-15 source vectors"}


def _validate_test_inference_receipt(receipt: dict[str, Any], *, dataset: str,
                                    method: str, training_rows: int,
                                    query_coordinates: str, query_ids: str) -> None:
    """Bind score inputs to a completed, gated inference result."""
    if receipt.get("status") != "complete" or receipt.get("purpose") != "inference":
        raise ValueError("coordinate receipt is not a completed inference receipt")
    if receipt.get("dataset") != dataset:
        raise ValueError("coordinate receipt dataset differs from score configuration")
    receipt_method = receipt.get("method", receipt.get("recipe_id"))
    if receipt_method != method:
        raise ValueError("coordinate receipt method differs from score configuration")
    receipt_rows = receipt.get("training_size", receipt.get("training_rows", receipt.get("train_rows")))
    if receipt_rows is None or int(receipt_rows) != int(training_rows):
        raise ValueError("coordinate receipt training size differs from score configuration")
    inference_gate = receipt.get("test_gate")
    expected_context = {"method": method, "training_size": int(training_rows)}
    if (not isinstance(inference_gate, dict)
            or inference_gate.get("purpose") != "inference"
            or inference_gate.get("dataset") != dataset
            or inference_gate.get("context") != expected_context):
        raise ValueError("coordinate receipt lacks a matching inference-purpose gate receipt")

    # Native and frozen Parametric inference receipts use a top-level test
    # identity; some runner receipts instead store the same data by role.
    role = receipt.get("inference_roles", {}).get("test_queries")
    if role is not None:
        coordinate = role.get("coordinates", {})
        id_path, id_sha = role.get("ids_path"), role.get("ids_sha256")
    else:
        coordinate = receipt.get("coordinates", {})
        id_path, id_sha = receipt.get("test_ids_path"), receipt.get("test_ids_sha256")
    if not isinstance(coordinate, dict) or not coordinate.get("path") or not coordinate.get("sha256"):
        raise ValueError("coordinate receipt lacks a test-query coordinate path/hash")
    if not id_path or not id_sha:
        raise ValueError("coordinate receipt lacks a test-query ID path/hash")

    expected_coordinates = Path(query_coordinates).resolve()
    expected_ids = Path(query_ids).resolve()
    recorded_coordinates = Path(coordinate["path"]).resolve()
    recorded_ids = Path(id_path).resolve()
    if recorded_coordinates != expected_coordinates or file_sha256(recorded_coordinates) != coordinate["sha256"]:
        raise ValueError("scored query coordinates differ from the gated inference receipt")
    if recorded_ids != expected_ids or file_sha256(recorded_ids) != id_sha:
        raise ValueError("scored query IDs differ from the gated inference receipt")


def _cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query-map", required=True)
    p.add_argument("--reference-map", required=True)
    p.add_argument("--query-ids", required=True, help="stable int64 ID .npy in query coordinate order")
    p.add_argument("--reference-ids", required=True, help="stable int64 ID .npy in reference coordinate order")
    p.add_argument("--truth-dir", help="saved truth CSR folder; otherwise build from source vectors")
    p.add_argument("--query-source")
    p.add_argument("--reference-source")
    p.add_argument("--source-metric", choices=("cosine", "squared_l2"))
    p.add_argument("--query-source-role", help="registered source role for bounded source-distance diagnostics")
    p.add_argument("--query-source-prefix-rows", type=int,
                   help="optional prefix of the selected query source role")
    p.add_argument("--reference-source-role", action="append", default=[],
                   help="registered source reference role; repeat in coordinate/ID concatenation order")
    p.add_argument("--out", required=True)
    p.add_argument("--query-identity", required=True)
    p.add_argument("--reference-identity", required=True)
    p.add_argument("--code-id", required=True, help="commit or immutable code digest")
    p.add_argument("--config", default="{}", help="JSON scorer config, included in identity")
    p.add_argument("--chunk-rows", type=int, default=65536)
    p.add_argument("--map-device", choices=("cpu", "tree", "cuda"), default="cpu",
                   help="tree uses exact CPU cKDTree candidate pruning and FP64 reranking; cuda uses leased exhaustive GPU ranks")
    p.add_argument("--source-truth-device", choices=("cpu", "cuda"), default="cpu",
                   help="cuda uses leased FP32 GEMM exhaustive source truth; otherwise use the CPU oracle")
    p.add_argument("--query-batch", type=int, default=8)
    p.add_argument("--reference-tile", type=int, default=262144)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--eligible-mask", help="optional bool .npy over map references")
    p.add_argument("--role-manifest", help="verified role manifest required for sealed-test scoring")
    p.add_argument("--test-gate-path", help="immutable manager-issued sealed-test gate JSON")
    p.add_argument("--test-gate-sha256", help="SHA-256 of the immutable sealed-test gate")
    p.add_argument("--test-gate-grant", help="grant ID within the sealed-test gate")
    p.add_argument("--coordinate-receipt", help="gated sealed-test inference complete.json")
    p.add_argument("--budgets", default="15,250,2000", help="comma-separated positive budgets")
    p.add_argument("--scaled-fractions", default="0.0001,0.001,0.01",
                   help="reference fractions; default is 0.01%%, 0.1%%, 1%% with half-up rounding")
    args = p.parse_args()
    user_config = json.loads(args.config)
    truth_dir = Path(args.truth_dir) if args.truth_dir else None
    truth_metadata = json.loads((truth_dir / "truth.json").read_text()) if truth_dir else {}
    is_test_score = (user_config.get("query_role") == "test_queries"
                     or truth_metadata.get("query_role") == "test_queries")
    gate_values = (args.test_gate_path, args.test_gate_sha256, args.test_gate_grant)
    test_gate_receipt = None
    coordinate_receipt_identity = None
    if is_test_score:
        if not all(gate_values) or not args.role_manifest or not args.coordinate_receipt:
            raise ValueError("sealed-test scoring requires gate path/SHA/grant, role manifest, and gated inference receipt")
        if (user_config.get("query_role") != "test_queries"
                or truth_metadata.get("query_role") != "test_queries"):
            raise ValueError("scorer configuration and saved truth must both identify the sealed test query role")
        if (not truth_dir or args.query_source or args.reference_source
                or not args.query_source_role or not args.reference_source_role):
            raise ValueError("sealed-test scoring requires saved truth and gated source-role selectors")
        required_config = ("dataset_id", "training_rows", "reference_panel", "method")
        if any(user_config.get(key) is None for key in required_config):
            raise ValueError("sealed-test scoring config must bind dataset, training size, reference panel, and method")
        truth_files_for_gate = {
            "truth_manifest": truth_dir / "truth.json",
            "truth_offsets": truth_dir / "offsets.i64.npy",
            "truth_ids": truth_dir / "ids.i64.npy",
            "truth_weights": truth_dir / "weights.f64.npy",
            "truth_eligible_counts": truth_dir / "eligible-counts.i64.npy",
            "truth_source_cutoff": truth_dir / "source-cutoff.f32.npy",
        }
        artifacts_for_gate = {
            "query_coordinates": args.query_map,
            "reference_coordinates": args.reference_map,
            "query_ids": args.query_ids,
            "reference_ids": args.reference_ids,
            "coordinate_receipt": args.coordinate_receipt,
            **{name: str(path) for name, path in truth_files_for_gate.items()},
        }
        # Test source vectors are needed only for the registered false-neighbor
        # source-distance excess diagnostic. Bind the exact role selector/ID
        # files and the small upstream verification receipt before opening the
        # source store; the role manifest itself is independently hash-bound by
        # require_test_gate. Never hash the full embedding payload here.
        role_manifest_value = json.loads(Path(args.role_manifest).read_text())
        if args.query_source_role != "test_queries":
            raise ValueError("sealed-test source query role must be test_queries")
        expected_test_reference_roles = _registered_reference_roles(user_config["reference_panel"])
        if args.reference_source_role != expected_test_reference_roles:
            raise ValueError("sealed-test source reference roles/order differ from the registered panel")

        def bound_role_file(role, *, ids=False):
            section = "role_id_arrays" if ids else "role_arrays"
            digest_section = "role_id_sha256" if ids else "role_array_sha256"
            try:
                value = role_manifest_value[section][role]
                expected_digest = role_manifest_value[digest_section][role]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"sealed-test role manifest lacks bound {section}[{role}]") from exc
            path = Path(value)
            path = path if path.is_absolute() else Path(args.role_manifest).resolve().parent / path
            if not expected_digest:
                raise ValueError(f"sealed-test role manifest lacks a {role} artifact hash")
            artifacts_for_gate[f"source_{'ids' if ids else 'selector'}_{role}"] = str(path.resolve())
            return path.resolve()

        for role in [args.query_source_role, *args.reference_source_role]:
            bound_role_file(role)
            bound_role_file(role, ids=True)
        source_meta = role_manifest_value.get("source", {})
        source_identity = role_manifest_value.get("source_store_identity") or source_meta.get("source_store_identity")
        if isinstance(source_identity, dict) and source_identity.get("verification_receipt_path"):
            artifacts_for_gate["source_verification_receipt"] = source_identity["verification_receipt_path"]
        elif source_meta.get("vector_receipt_path"):
            artifacts_for_gate["source_verification_receipt"] = source_meta["vector_receipt_path"]
        else:
            raise ValueError("sealed-test scoring requires a manifest-bound source verification receipt")
        if args.eligible_mask:
            artifacts_for_gate["eligible_mask"] = args.eligible_mask
        try:
            from .test_gate import require_test_gate
        except ImportError:  # direct script invocation
            from test_gate import require_test_gate
        test_gate_receipt = require_test_gate(
            {"test_gate_path": args.test_gate_path,
             "test_gate_sha256": args.test_gate_sha256,
             "test_gate_grant": args.test_gate_grant},
            purpose="score", dataset=user_config["dataset_id"],
            role_manifest_path=args.role_manifest,
            context={"reference_panel": user_config["reference_panel"],
                     "training_size": _test_panel_training_size(
                         user_config["reference_panel"], int(user_config["training_rows"])),
                     "method": user_config["method"]},
            artifacts=artifacts_for_gate)
        truth_gate_receipt = truth_metadata.get("test_gate")
        panel_training_size = _test_panel_training_size(
            user_config["reference_panel"], int(user_config["training_rows"]))
        expected_truth_context = {"reference_panel": user_config["reference_panel"],
                                  "training_size": panel_training_size}
        if (not isinstance(truth_gate_receipt, dict)
                or truth_gate_receipt.get("purpose") != "truth"
                or truth_gate_receipt.get("dataset") != user_config["dataset_id"]
                or truth_gate_receipt.get("context") != expected_truth_context):
            raise ValueError("saved sealed-test truth lacks a matching truth-purpose gate receipt")
        if (_canonical_reference_panel(truth_metadata.get("reference_role", "")) != user_config["reference_panel"]
                or truth_metadata.get("manifest_file_sha256") != test_gate_receipt["role_manifest_sha256"]
                or truth_gate_receipt.get("role_manifest_sha256") != test_gate_receipt["role_manifest_sha256"]
                or truth_gate_receipt.get("test_query_selector_sha256") != test_gate_receipt["test_query_selector_sha256"]
                or truth_gate_receipt.get("test_query_ids_sha256") != test_gate_receipt["test_query_ids_sha256"]
                or truth_metadata.get("training_size") != panel_training_size
                or truth_metadata.get("test_query_vectors_opened") is not True):
            raise ValueError("saved test truth role/panel/selector bindings differ from score gate")
        # Validate the actual inference receipt after the gate has verified its
        # immutable hash, but before loading any coordinate or score array.
        coordinate_receipt = json.loads(Path(args.coordinate_receipt).read_text())
        _validate_test_inference_receipt(
            coordinate_receipt,
            dataset=user_config["dataset_id"],
            method=user_config["method"],
            training_rows=int(user_config["training_rows"]),
            query_coordinates=args.query_map,
            query_ids=args.query_ids,
        )
        coordinate_receipt_identity = {
            "path": str(Path(args.coordinate_receipt).resolve()),
            "sha256": file_sha256(args.coordinate_receipt),
            "dataset": coordinate_receipt["dataset"],
            "method": coordinate_receipt.get("method", coordinate_receipt.get("recipe_id")),
            "training_size": int(coordinate_receipt.get(
                "training_size", coordinate_receipt.get("training_rows", coordinate_receipt.get("train_rows")))),
            "query_coordinates": coordinate_receipt.get("coordinates") or
                                 coordinate_receipt.get("inference_roles", {}).get("test_queries", {}).get("coordinates"),
            "test_ids_sha256": coordinate_receipt.get("test_ids_sha256") or
                               coordinate_receipt.get("inference_roles", {}).get("test_queries", {}).get("ids_sha256"),
        }
    elif any(gate_values) or args.coordinate_receipt:
        raise ValueError("test gate parameters may only be used for sealed-test scoring")
    elif bool(args.query_source_role) != bool(args.reference_source_role):
        raise ValueError("source role selectors require both query and reference roles")
    elif args.role_manifest and not args.query_source_role:
        raise ValueError("a non-test role manifest requires explicit source query/reference roles")
    elif args.query_source_role and not args.role_manifest:
        raise ValueError("source query/reference roles require a verified role manifest")
    elif args.query_source_role and (args.query_source or args.reference_source):
        raise ValueError("use either source role selectors or source NPY inputs, not both")
    qm, rm = _load(args.query_map), _load(args.reference_map)
    qi, ri = _load(args.query_ids), _load(args.reference_ids)
    qs = _load(args.query_source) if args.query_source else None
    rs = _load(args.reference_source) if args.reference_source else None
    source_role_store = None
    source_role_rows = None
    source_role_identity = None
    source_metric = args.source_metric
    if args.query_source_role:
        if args.query_source_role == "test_queries" and not is_test_score:
            raise ValueError("test source-role reads require the immutable sealed-test score gate")
        expected_query_role = ("train_512k" if user_config.get("query_role") == "fitted_train_prefix4096"
                               else user_config.get("query_role"))
        if expected_query_role != args.query_source_role:
            raise ValueError("source query role differs from the score configuration")
        expected_prefix = (4096 if user_config.get("query_role") == "fitted_train_prefix4096" else None)
        if args.query_source_prefix_rows != expected_prefix:
            raise ValueError("source query prefix differs from the registered score configuration")
        expected_reference_roles = _registered_reference_roles(user_config.get("reference_panel", ""))
        if args.reference_source_role != expected_reference_roles:
            raise ValueError("source reference roles/order differ from the registered panel")
        source_role_store, qs, source_role_rows, source_role_identity = _open_bound_source_roles(
            args.role_manifest, args.query_source_role, args.reference_source_role,
            qi, ri, query_prefix_rows=args.query_source_prefix_rows)
        if source_role_identity["manifest_id"] != user_config.get("role_manifest_id",
                                                                    source_role_identity["manifest_id"]):
            source_role_store.close()
            raise ValueError("source role manifest differs from score configuration")
        if source_role_identity["manifest_path"] != str(Path(args.role_manifest).resolve()):
            source_role_store.close()
            raise ValueError("source role manifest path is not canonical")
        if user_config.get("dataset_id") != json.loads(Path(args.role_manifest).read_text()).get("dataset_id"):
            source_role_store.close()
            raise ValueError("source role manifest dataset differs from score configuration")
        source_metric = source_role_identity["arithmetic_metric"]
        if args.source_metric and args.source_metric != source_metric:
            source_role_store.close()
            raise ValueError("explicit source metric differs from verified role manifest")
    if is_test_score and int(truth_metadata.get("reference_count", -1)) != len(ri):
        raise ValueError("saved test truth reference population differs from scored reference IDs")
    if truth_dir is not None:
        truth = {"offsets": _load(truth_dir / "offsets.i64.npy"), "ids": _load(truth_dir / "ids.i64.npy"),
                 "weights": _load(truth_dir / "weights.f64.npy"), "eligible_counts": _load(truth_dir / "eligible-counts.i64.npy"),
                 "cutoff": _load(truth_dir / "source-cutoff.f32.npy")}
        metadata = json.loads((truth_dir / "truth.json").read_text())
        truth.update(metadata)
    else:
        if not all((args.query_source, args.reference_source, args.source_metric)):
            p.error("provide --truth-dir or query/reference source arrays and --source-metric")
        qs, rs = _load(args.query_source), _load(args.reference_source)
        if args.source_truth_device == "cuda":
            try: from .truth_gpu import build_truth_gpu
            except ImportError: from truth_gpu import build_truth_gpu
            truth = build_truth_gpu(qs, rs, qi, ri, args.source_metric, k=args.k,
                                   query_batch=args.query_batch,
                                   reference_chunk_rows=args.reference_tile)
        else:
            truth = build_truth(qs, rs, qi, ri, args.source_metric, k=args.k, chunk_rows=args.chunk_rows)
        truth_dir = Path(args.out) / "truth"
        save_truth(truth, truth_dir)
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    scaled_fractions = [float(x) for x in args.scaled_fractions.split(",") if x.strip()]
    mask = _load(args.eligible_mask).astype(bool, copy=False) if args.eligible_mask else None
    rank_result = None
    if args.map_device == "cuda":
        try: from .map_rank_gpu import exact_map_rank_gpu
        except ImportError: from map_rank_gpu import exact_map_rank_gpu
        rank_result = exact_map_rank_gpu(qm, rm, qi, ri, truth, eligible_ref_mask=mask,
                                         k=args.k, query_batch=args.query_batch,
                                         reference_chunk_rows=args.reference_tile)
    elif args.map_device == "tree":
        try: from .map_rank_tree import exact_map_rank_tree
        except ImportError: from map_rank_tree import exact_map_rank_tree
        rank_result = exact_map_rank_tree(qm, rm, qi, ri, truth, eligible_ref_mask=mask,
                                          k=args.k)
    comparison_identity = {
        "query_ids_sha256": array_sha256(np.asarray(qi, dtype=np.int64)),
        "reference_ids_set_sha256": array_sha256(np.sort(np.asarray(ri, dtype=np.int64))),
        "truth_identity_sha256": truth_identity_sha256(truth),
        "map_dimensions": int(qm.shape[1]),
        "reference_count": int(len(ri)),
        "training_rows": user_config.get("training_rows"),
        "reference_panel": user_config.get("reference_panel"),
        "query_role": user_config.get("query_role"),
        "method": user_config.get("method"),
    }
    result = score_exact(qm, rm, qi, ri, truth, budgets=budgets, eligible_ref_mask=mask,
                         query_source=qs if source_role_store is None else None,
                         reference_source=rs if source_role_store is None else None,
                         source_metric=source_metric,
                         chunk_rows=args.chunk_rows, k=args.k, scaled_fractions=scaled_fractions,
                         rank_result=rank_result, comparison_identity=comparison_identity)
    source_excess_receipt = None
    if source_role_store is not None:
        if truth.get("metric") != source_metric:
            source_role_store.close()
            raise ValueError("verified role source metric differs from saved source truth")
        try:
            result["top15_source_distance_excess"], source_excess_receipt = _top15_source_excess(
                source_role_store, source_role_rows, qs, result, truth["cutoff"], source_metric)
        finally:
            source_role_store.close()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    filenames = {}
    for key, value in result.items():
        if not isinstance(value, np.ndarray): continue
        filename = f"{key}.npy"; np.save(out / filename, value, allow_pickle=False); filenames[key] = filename
    execution_config = {"map_device": args.map_device,
                        "source_truth_device": truth.get("backend"),
                        "source_distance_read_policy": (source_excess_receipt.get("read_policy")
                                                         if source_excess_receipt else
                                                         "role-source-top15" if args.query_source_role else None),
                        "query_batch": args.query_batch,
                        "reference_tile_rows": args.reference_tile,
                        "cpu_chunk_rows": args.chunk_rows,
                        "k": args.k, "budgets": budgets,
                        "scaled_fractions": scaled_fractions}
    config = {"user": user_config, "execution": execution_config}
    input_paths = [args.query_map, args.reference_map, args.query_ids, args.reference_ids]
    if args.coordinate_receipt: input_paths.append(args.coordinate_receipt)
    if args.query_source: input_paths += [args.query_source, args.reference_source]
    if args.role_manifest: input_paths.append(args.role_manifest)
    if source_role_identity is not None:
        query_binding = source_role_identity["query"]
        input_paths.extend(query_binding[key] for key in ("rows_path", "ids_path") if key in query_binding)
        for role in source_role_identity["reference_roles"]:
            input_paths.extend(role[key] for key in ("rows_path", "ids_path") if key in role)
    if args.eligible_mask: input_paths += [args.eligible_mask]
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    code_files = [Path(__file__).resolve(), Path(__file__).with_name("truth.py").resolve(),
                  Path(__file__).with_name("truth_gpu.py").resolve(), Path(__file__).with_name("map_rank_gpu.py").resolve(),
                  Path(__file__).with_name("map_rank_tree.py").resolve(),
                  Path(__file__).with_name("test_gate.py").resolve(),
                  Path(__file__).with_name("source_store.py").resolve()]
    truth_files = ([truth_dir / "truth.json", truth_dir / "offsets.i64.npy", truth_dir / "ids.i64.npy",
                    truth_dir / "weights.f64.npy", truth_dir / "eligible-counts.i64.npy",
                    truth_dir / "source-cutoff.f32.npy"] if truth_dir else [])
    identity = {"query_identity": args.query_identity, "reference_identity": args.reference_identity,
                "code_id": args.code_id,
                "source_role_identity": source_role_identity,
                "source_excess_read": source_excess_receipt,
                "code_sha256": {str(x): file_sha256(x) for x in code_files},
                "config": config,
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "input_sha256": {str(x): file_sha256(x) for x in input_paths},
                "truth_artifact_sha256": {str(x): file_sha256(x) for x in truth_files},
                "truth_identity": {k: truth.get(k) for k in ("metric", "backend", "distance_arithmetic", "tie_policy",
                                                               "query_ids_sha256", "reference_ids_sha256",
                                                               "reference_ids_set_sha256")},
                "sealed_test_gate": test_gate_receipt,
                "sealed_test_inference_receipt": coordinate_receipt_identity,
                "map_rank_identity": ({k: rank_result.get(k) for k in
                                       ("backend", "distance_arithmetic", "tie_policy", "candidate_radius_policy",
                                        "query_ids_sha256", "reference_ids_set_sha256")}
                                      if rank_result is not None else
                                      {"backend": "numpy-cpu-float64-exhaustive",
                                       "distance_arithmetic": "FP64 coordinate subtraction; sequential squared-component sum in dimension order",
                                       "tie_policy": "exact-float64-distance-equality; fractional-credit-within-boundary-tie"})}
    identity["score_identity_sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    summary = {"identity": identity, "query_artifact_identity": args.query_identity,
               "reference_artifact_identity": args.reference_identity,
               "truth_dir": str(truth_dir) if truth_dir else None,
               "comparison_identity": comparison_identity,
               "source_role_identity": source_role_identity,
               "source_distance_excess": source_excess_receipt,
               "test_gate": test_gate_receipt,
               "test_inference_receipt": coordinate_receipt_identity,
               "score": _summary(result, k=args.k), "arrays": filenames,
               "budgets": budgets, "scaled_fractions": scaled_fractions,
               "budget_rounding": "scaled requested B=nearest-integer-half-up(fraction*full-reference-count-after-self-exclusion); actual B clipped to eligible view count",
               "device": {"map": args.map_device, "source_truth": truth.get("backend")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=_jsonable) + "\n")
    print(json.dumps({"out": str(out), "score_identity_sha256": identity["score_identity_sha256"],
                      "mean_recall": {b: v["mean_recall"] for b, v in summary["score"]["budgets"].items()}}, sort_keys=True))


if __name__ == "__main__":
    _cli()
