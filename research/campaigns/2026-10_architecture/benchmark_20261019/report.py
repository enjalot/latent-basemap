"""Small report builders for exact benchmark scorer outputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .metrics import _map_distance, paired_query_bootstrap, score_cohorts
    from .truth import source_distances
except ImportError:
    from metrics import _map_distance, paired_query_bootstrap, score_cohorts
    from truth import source_distances


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _manifest_role_artifacts(role_manifest_path, query_role="dev_queries"):
    """Resolve and verify role sidecars from whichever frozen manifest is supplied."""
    manifest_path = Path(role_manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())

    def role_path(section, role):
        value = manifest.get(section, {}).get(role)
        if value is None:
            raise ValueError(f"role manifest lacks {section}[{role}]")
        path = Path(value)
        return (path if path.is_absolute() else manifest_path.parent / path).resolve()

    rows_path = role_path("role_arrays", query_role)
    ids_path = role_path("role_id_arrays", query_role)
    rows_sha, ids_sha = _file_sha256(rows_path), _file_sha256(ids_path)
    declared_rows_sha = manifest.get("role_array_sha256", {}).get(query_role)
    declared_ids_sha = manifest.get("role_id_sha256", {}).get(query_role)
    if manifest.get("identity_status") == "verified" and (not declared_rows_sha or not declared_ids_sha):
        raise ValueError("verified role manifest must bind the ordered query rows and IDs")
    if declared_rows_sha and rows_sha != declared_rows_sha:
        raise ValueError("manifest query-role row artifact SHA mismatch")
    if declared_ids_sha and ids_sha != declared_ids_sha:
        raise ValueError("manifest query-role ID artifact SHA mismatch")
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    expected = manifest.get("role_sizes", {}).get(query_role)
    if (rows.ndim != 1 or ids.ndim != 1 or len(rows) != len(ids)
            or (expected is not None and len(ids) != int(expected))):
        raise ValueError("manifest query-role rows and IDs are not aligned to its declared count")
    return {"manifest": manifest, "manifest_path": manifest_path,
            "manifest_sha256": _file_sha256(manifest_path),
            "role_rows_path": rows_path, "role_rows_sha256": rows_sha,
            "role_ids_path": ids_path, "role_ids_sha256": ids_sha}


def compare_methods(result_a, result_b, budget=250, seed=20261019, n_boot=2000,
                    groups=None, cohort_labels=None, cohort_min_queries=30):
    """Paired same-query comparison with optional family-grouped cohort CIs."""
    identity_a = result_a.get("comparison_identity")
    identity_b = result_b.get("comparison_identity")
    required = ("query_ids_sha256", "reference_ids_set_sha256", "truth_identity_sha256",
                "map_dimensions", "reference_count", "training_rows", "reference_panel", "query_role")
    if not isinstance(identity_a, dict) or not isinstance(identity_b, dict):
        raise ValueError("method comparison requires bound comparison identities")
    missing = [key for key in required if identity_a.get(key) is None or identity_b.get(key) is None]
    if missing:
        raise ValueError(f"method comparison identities are incomplete: {missing}")
    mismatch = [key for key in required if identity_a[key] != identity_b[key]]
    if mismatch:
        raise ValueError(f"paired methods differ in registered query/reference identity: {mismatch}")
    ba = np.asarray(result_a["budgets"])
    bb = np.asarray(result_b["budgets"])
    index_a = np.flatnonzero(ba == budget)
    index_b = np.flatnonzero(bb == budget)
    if len(index_a) != 1 or len(index_b) != 1:
        raise ValueError(f"budget {budget} must appear exactly once in both results")
    a, b = np.asarray(result_a["recall"])[:, index_a[0]], np.asarray(result_b["recall"])[:, index_b[0]]
    if a.shape != b.shape:
        raise ValueError("paired comparison requires the same query panel")
    if groups is not None and np.asarray(groups).shape != a.shape:
        raise ValueError("bootstrap group labels must match paired query scores")

    def effect(left, right, query_groups):
        mean_left, mean_right = float(left.mean()), float(right.mean())
        paired = paired_query_bootstrap(left, right, n_boot=n_boot, seed=seed,
                                        groups=query_groups)
        paired_pp = dict(paired)
        paired_pp["mean_difference"] *= 100
        paired_pp["ci95_percentile"] = (100 * np.asarray(paired_pp["ci95_percentile"])).tolist()
        return {"method_a_mean_recall": mean_left, "method_b_mean_recall": mean_right,
                "method_a_minus_b_percentage_points": 100 * (mean_left - mean_right),
                "method_a_over_b_ratio": mean_left / mean_right if mean_right != 0 else None,
                "paired_difference": paired,
                "paired_difference_percentage_points": paired_pp}

    whole = effect(a, b, groups)
    result = {"budget": int(budget), "method_a": identity_a.get("method"), "method_b": identity_b.get("method"),
              **whole, "comparison_identity": {key: identity_a[key] for key in required}}
    result["uncertainty"] = {"bootstrap_replicates": int(n_boot), "seed": int(seed),
                             "resampling_unit": ("family" if groups is not None else "query"),
                             "interval": "95% pointwise percentile; conditional on trained models and fixed references"}
    if groups is not None:
        _, group_counts = np.unique(np.asarray(groups), return_counts=True)
        result["uncertainty"].update({"query_count": int(len(a)),
                                     "family_count": int(len(group_counts)),
                                     "largest_family_query_count": int(group_counts.max()) if len(group_counts) else 0})
    if cohort_labels is not None:
        labels = np.asarray(cohort_labels)
        if labels.shape != a.shape:
            raise ValueError("one cohort label is required per paired query")
        if cohort_min_queries < 1:
            raise ValueError("cohort_min_queries must be positive")
        cohort_rows = []
        for label in np.unique(labels):
            text = str(label)
            mask = labels == label
            count = int(mask.sum())
            row = {"cohort": text, "query_count": count}
            cohort_groups = None if groups is None else np.asarray(groups)[mask]
            if cohort_groups is not None:
                _, group_counts = np.unique(cohort_groups, return_counts=True)
                row.update({"family_count": int(len(group_counts)),
                            "largest_family_query_count": int(group_counts.max()) if len(group_counts) else 0})
            if text.strip().lower() in {"", "unknown", "__unknown__", "none", "null", "n/a", "na"}:
                row["status"] = "unsupported_unknown"
            elif count < cohort_min_queries:
                row["status"] = "unsupported_minimum_queries"
            else:
                row["status"] = "scored"
                row["effect"] = effect(a[mask], b[mask], cohort_groups)
                row["bootstrap_resampling_units"] = (int(len(np.unique(cohort_groups)))
                                                       if cohort_groups is not None else count)
            cohort_rows.append(row)
        result["cohort_comparisons"] = cohort_rows
        result["cohort_minimum_queries"] = int(cohort_min_queries)
    return result


def make_report(result, cohort_labels=None, cohort_min_queries=30, comparisons=None):
    """Build a compact JSON-ready report from per-query score arrays."""
    out = {"queries": int(len(result["coverage"])),
           "mean_coverage": float(np.mean(result["coverage"])) if len(result["coverage"]) else None,
           "budgets": {},
           "rank_category_names": ["recovered_by_15", "newly_recovered_16_to_250",
                                   "newly_recovered_251_to_2000", "eligible_beyond_2000", "excluded"],
           "rank_category_masses": (np.mean(result["categories_15_250_2000_beyond_excluded"], axis=0).tolist()
                                    if result["categories_15_250_2000_beyond_excluded"].shape[1] else None)}
    budget_labels = result.get("budget_labels", np.asarray([f"B{b}" for b in result["budgets"]]))
    for i, budget in enumerate(budget_labels):
        vals = result["recall"][:, i]
        conditional = result["conditional_recall"][:, i]
        valid = np.isfinite(conditional)
        out["budgets"][str(budget)] = {
            "mean_unconditional_recall": float(vals.mean()),
            "mean_conditional_recall_query_mean": float(conditional[valid].mean()) if valid.any() else None,
            "mean_conditional_recall_mass_weighted": (float(vals.sum() / np.sum(result["coverage"]))
                                                       if np.sum(result["coverage"]) else None),
            "undefined_conditional_query_count": int((~valid).sum()),
            "query_recall_p05": float(np.quantile(vals, .05)) if len(vals) else None,
            "query_recall_p50": float(np.quantile(vals, .50)) if len(vals) else None,
            "query_recall_p95": float(np.quantile(vals, .95)) if len(vals) else None,
            "query_recall_p99": float(np.quantile(vals, .99)) if len(vals) else None,
            "mean_requested_B_over_full_reference_count": float(np.mean(result["requested_budget_over_full_reference_count"][:, i])) if len(vals) else None,
            "mean_actual_B_over_eligible_reference_count": float(np.mean(result["actual_budget_over_eligible_reference_count"][:, i])) if len(vals) else None,
        }
    if cohort_labels is not None:
        out["cohorts"] = score_cohorts(result, cohort_labels, min_queries=cohort_min_queries)
    if comparisons:
        out["paired_comparisons"] = comparisons
    return out


def make_registered_report(result, *, query_ids, query_role_ids_path,
                           query_role_ids_sha256, cohort_labels_path,
                           cohort_receipt_path, query_role_rows_path,
                           role_manifest_sha256, reporting_registration_path,
                           role_manifest_id, score_identity_sha256,
                           role_manifest_path=None):
    """Bind a dev report to registered scoring, ordered IDs, and frozen cohorts.

    This fails closed on reordered IDs, changed label arrays, or a report
    configuration that differs from reporting-v1. Cohorts below the registered
    support threshold are represented as unsupported, never as zero recall.
    """
    query_ids = np.asarray(query_ids)
    if query_ids.ndim != 1 or query_ids.dtype.kind not in "iu":
        raise ValueError("report query IDs must be a one-dimensional integer array")
    query_ids_sha = _array_sha256(query_ids)
    ids_path = Path(query_role_ids_path)
    if _file_sha256(ids_path) != query_role_ids_sha256:
        raise ValueError("query role stable-ID artifact SHA mismatch")
    role_ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if role_ids.shape != query_ids.shape or not np.array_equal(role_ids, query_ids):
        raise ValueError("report query IDs/order do not match registered development role")

    labels_path = Path(cohort_labels_path)
    receipt_path = Path(cohort_receipt_path)
    receipt = json.loads(receipt_path.read_text())
    labels_sha = _file_sha256(labels_path)
    label_name = labels_path.name
    output_receipt = receipt.get("outputs", {}).get(label_name)
    if not output_receipt or output_receipt.get("sha256") != labels_sha:
        raise ValueError("cohort labels are not bound by the frozen cohort receipt")
    if receipt.get("role_manifest_id") != role_manifest_id:
        raise ValueError("cohort receipt is bound to a different role manifest")
    if receipt.get("role_manifest_sha256") != role_manifest_sha256:
        raise ValueError("cohort receipt is bound to a different role manifest file")
    role_rows_path = Path(query_role_rows_path)
    role_rows_sha = _file_sha256(role_rows_path)
    if (receipt.get("dev_role_path") is None or
            Path(receipt["dev_role_path"]).resolve() != role_rows_path.resolve() or
            receipt.get("dev_role_sha256") != role_rows_sha):
        raise ValueError("cohort labels do not bind the registered ordered development role rows")
    metadata_only_test_labels_accessed = False
    if receipt.get("schema") == "benchmark-report-cohort-label-binding-v1":
        upstream = receipt.get("source_cohort_receipt", {})
        upstream_path = Path(upstream.get("path", ""))
        upstream_checks = receipt.get("checks", {})
        if (receipt.get("role") != "dev_queries"
                or Path(receipt.get("labels", {}).get("path", "")).resolve() != labels_path.resolve()
                or receipt.get("labels", {}).get("sha256") != labels_sha
                or not upstream_path.is_file()
                or _file_sha256(upstream_path) != upstream.get("sha256")
                or upstream_checks.get("embedding_values_opened") is not False
                or upstream_checks.get("model_outputs_opened") is not False
                or upstream_checks.get("scores_or_outcomes_opened") is not False):
            raise ValueError("role-specific cohort binding lacks a metadata-only dev extraction proof")
        metadata_receipt = json.loads(upstream_path.read_text())
        label_axis = metadata_receipt.get("roles", {}).get("dev_queries", {}).get(
            "dimensions", {}).get(receipt.get("dimension"), {})
        upstream_label = label_axis.get("labels", {})
        audit_binding = receipt.get("role_audit", {})
        audit_path = Path(audit_binding.get("path", ""))
        if (metadata_receipt.get("status") != "complete"
                or metadata_receipt.get("role_manifest", {}).get("manifest_id") != role_manifest_id
                or metadata_receipt.get("role_manifest", {}).get("sha256") != role_manifest_sha256
                or "dev_queries" not in metadata_receipt.get("roles", {})
                or upstream_label.get("sha256") != labels_sha
                or not audit_path.is_file()
                or _file_sha256(audit_path) != audit_binding.get("sha256")):
            raise ValueError("upstream metadata cohort receipt is not bound to the development role")
        audit_receipt = json.loads(audit_path.read_text())
        if (audit_receipt.get("status") != "passed" or audit_receipt.get("failures")
                or audit_receipt.get("manifest_id") != role_manifest_id
                or audit_receipt.get("manifest_sha256") != role_manifest_sha256
                or (role_manifest_path is not None
                    and Path(audit_receipt.get("manifest_path", "")).resolve()
                    != Path(role_manifest_path).resolve())
                or (role_manifest_path is not None
                    and Path(metadata_receipt.get("role_manifest", {}).get("path", "")).resolve()
                    != Path(role_manifest_path).resolve())):
            raise ValueError("role-specific cohort binding lacks a passed audit for this exact manifest")
        metadata_only_test_labels_accessed = bool(receipt.get("test_metadata_labels_accessed"))
        if metadata_only_test_labels_accessed != ("test_queries" in metadata_receipt.get("roles", {})):
            raise ValueError("metadata-only test label access is misreported")
    elif receipt.get("checks", {}).get("test_role_or_test_labels_opened") is not False:
        # Preserve the historical, stricter receipt contract.
        raise ValueError("development cohort receipt does not affirm sealed test isolation")
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    if labels.shape != query_ids.shape or len(labels) != len(result["coverage"]):
        raise ValueError("cohort labels do not align with scored query rows")

    registration_path = Path(reporting_registration_path)
    registration = json.loads(registration_path.read_text())
    if registration.get("schema") != "benchmark-development-reporting-v1":
        raise ValueError("unsupported development reporting registration")
    if registration.get("query_role") != "dev_queries":
        raise ValueError("registered reporting role is not development queries")
    cohort_minimum = int(registration.get("cohorts", {}).get("minimum_queries", 0))
    if cohort_minimum < 1:
        raise ValueError("reporting registration has no valid cohort support minimum")
    if tuple(registration.get("primary_budgets", ())) != (15, 250, 2000):
        raise ValueError("reporting registration primary budgets changed")
    uncertainty = registration.get("uncertainty", {})
    if uncertainty.get("bootstrap_replicates") != 2000 or uncertainty.get("seed") != 20261019:
        raise ValueError("registered paired-bootstrap configuration changed")
    report = make_report(result, cohort_labels=labels,
                         cohort_min_queries=cohort_minimum)
    report["binding"] = {
        "schema": "benchmark-development-report-binding-v1",
        "score_identity_sha256": score_identity_sha256,
        "query_role": "dev_queries", "query_count": int(len(query_ids)),
        "query_ids_sha256": query_ids_sha,
        "query_role_ids_path": str(ids_path.resolve()),
        "query_role_ids_sha256": query_role_ids_sha256,
        "cohort_receipt_path": str(receipt_path.resolve()),
        "cohort_receipt_sha256": _file_sha256(receipt_path),
        "cohort_label_path": str(labels_path.resolve()),
        "cohort_label_sha256": labels_sha,
        "cohort_membership": "fixed-from-source-metadata-before-candidate-scores",
        "cohort_minimum_queries": cohort_minimum,
        "query_role_rows_path": str(role_rows_path.resolve()),
        "query_role_rows_sha256": role_rows_sha,
        "reporting_registration_path": str(registration_path.resolve()),
        "reporting_registration_sha256": _file_sha256(registration_path),
        "role_manifest_id": role_manifest_id,
        "role_manifest_path": (str(Path(role_manifest_path).resolve())
                                if role_manifest_path is not None else None),
        "unsupported_cohorts_are_missing": True,
        "test_role_or_test_labels_opened": metadata_only_test_labels_accessed,
        "metadata_only_test_labels_accessed": metadata_only_test_labels_accessed,
        "bootstrap": registration.get("uncertainty"),
    }
    return report


def make_registered_report_from_manifest(result, *, query_ids, role_manifest_path,
                                         cohort_labels_path, cohort_receipt_path,
                                         reporting_registration_path,
                                         score_identity_sha256, query_role="dev_queries"):
    """Build a registered report using role paths resolved from a fresh manifest.

    This adapter is the report recipe entry point for replacement sampling
    manifests. It deliberately does not reuse paths from the superseded pilot.
    """
    binding = _manifest_role_artifacts(role_manifest_path, query_role=query_role)
    if query_role != "dev_queries":
        raise ValueError("registered report recipes require the development query role")
    return make_registered_report(
        result, query_ids=query_ids,
        query_role_ids_path=binding["role_ids_path"],
        query_role_ids_sha256=binding["role_ids_sha256"],
        cohort_labels_path=cohort_labels_path,
        cohort_receipt_path=cohort_receipt_path,
        query_role_rows_path=binding["role_rows_path"],
        role_manifest_sha256=binding["manifest_sha256"],
        reporting_registration_path=reporting_registration_path,
        role_manifest_id=binding["manifest"].get("manifest_id"),
        score_identity_sha256=score_identity_sha256,
        role_manifest_path=binding["manifest_path"])


def exact_geometry_diagnostics(query_source, reference_source, query_map,
                               reference_map, query_ids, reference_ids,
                               source_metric, *, k_values=(5, 15, 50, 100, 250, 500, 1000),
                               reference_chunk_rows=65536):
    """Exact bounded-population T/C/Q_NX/R_NX using distance-then-ID ranks.

    This NumPy implementation is the small CPU oracle and smoke path. Source
    ranks follow the scorer's registered FP32 source arithmetic; map ranks use
    FP64 coordinate differences with ordered component sums. Every distance
    tie is resolved by canonical stable ID before selecting a neighborhood.
    """
    qs, rs = np.asanyarray(query_source), np.asanyarray(reference_source)
    qm, rm = np.asanyarray(query_map), np.asanyarray(reference_map)
    qi, ri = np.asarray(query_ids), np.asarray(reference_ids)
    ks = tuple(int(k) for k in k_values)
    if not ks or any(k <= 0 for k in ks) or tuple(sorted(set(ks))) != ks:
        raise ValueError("k_values must be unique, strictly increasing positive integers")
    if reference_chunk_rows <= 0:
        raise ValueError("reference_chunk_rows must be positive")
    if qs.ndim != 2 or rs.ndim != 2 or qs.shape[1] != rs.shape[1]:
        raise ValueError("source query/reference vectors must have matching two-dimensional shape")
    if qm.ndim != 2 or rm.ndim != 2 or qm.shape[1] != rm.shape[1]:
        raise ValueError("map query/reference coordinates must have matching two-dimensional shape")
    if len(qs) != len(qm) or len(rs) != len(rm) or qi.shape != (len(qm),) or ri.shape != (len(rm),):
        raise ValueError("geometry inputs and IDs must be row-aligned")
    if qi.dtype.kind not in "iu" or ri.dtype.kind not in "iu" or len(np.unique(ri)) != len(ri):
        raise ValueError("geometry requires integer query IDs and unique integer reference IDs")
    if not np.isfinite(qm).all() or not np.isfinite(rm).all():
        raise ValueError("geometry map coordinates must be finite")
    if not np.isfinite(qs).all():
        raise ValueError("geometry source queries must be finite")
    kmax = max(ks)
    qn = len(qm)
    source_top_ids = np.full((qn, kmax), -1, dtype=np.int64)
    map_top_ids = np.full((qn, kmax), -1, dtype=np.int64)
    source_boundary_ties = np.zeros((qn, len(ks)), dtype=np.int64)
    map_boundary_ties = np.zeros((qn, len(ks)), dtype=np.int64)
    effective_population = np.zeros(qn, dtype=np.int64)
    trust_penalty = np.zeros((qn, len(ks)), dtype=np.float64)
    continuity_penalty = np.zeros((qn, len(ks)), dtype=np.float64)
    query_overlap = np.zeros((qn, len(ks)), dtype=np.float64)

    def take_top(old_d, old_ids, old_pos, new_d, new_ids, new_pos, limit):
        d = np.concatenate((old_d, new_d))
        ids = np.concatenate((old_ids, new_ids))
        pos = np.concatenate((old_pos, new_pos))
        order = np.lexsort((ids, d))[:limit]
        return d[order], ids[order], pos[order]

    # The registered panel is small enough that each query's complete distance
    # vectors fit in memory. Computing each source/map vector once avoids the
    # batch-shape-dependent FP32 BLAS drift that arose when union targets and
    # cutoff distances were recomputed in separate scans.
    for qrow in range(qn):
        positions = np.flatnonzero(ri != qi[qrow])
        ids = ri[positions].astype(np.int64, copy=False)
        srcd = source_distances(qs[qrow], rs[positions], source_metric)
        mapd = _map_distance(qm[qrow], rm[positions])
        eligible = len(positions)
        if eligible < kmax:
            raise ValueError(f"query {qrow} has fewer than maximum requested geometry neighbors")
        effective_population[qrow] = eligible
        source_order = np.lexsort((ids, srcd))
        map_order = np.lexsort((ids, mapd))
        source_top_ids[qrow] = ids[source_order[:kmax]]
        map_top_ids[qrow] = ids[map_order[:kmax]]
        # Ranks are exact inverse permutations under distance then stable ID.
        source_ranks = np.empty(eligible, dtype=np.int64)
        map_ranks = np.empty(eligible, dtype=np.int64)
        source_ranks[source_order] = np.arange(1, eligible + 1, dtype=np.int64)
        map_ranks[map_order] = np.arange(1, eligible + 1, dtype=np.int64)
        pos_by_id = {int(value): ix for ix, value in enumerate(ids)}
        source_neighbors_ix = np.asarray([pos_by_id[int(value)] for value in source_top_ids[qrow]])
        map_neighbors_ix = np.asarray([pos_by_id[int(value)] for value in map_top_ids[qrow]])
        source_cutoffs = np.asarray([srcd[source_order[k - 1]] for k in ks], dtype=np.float32)
        map_cutoffs = np.asarray([mapd[map_order[k - 1]] for k in ks], dtype=np.float64)
        source_boundary_ties[qrow] = np.count_nonzero(srcd[:, None] == source_cutoffs[None, :], axis=0)
        map_boundary_ties[qrow] = np.count_nonzero(mapd[:, None] == map_cutoffs[None, :], axis=0)
        for j, k in enumerate(ks):
            source_neighborhood = source_top_ids[qrow, :k]
            map_neighborhood = map_top_ids[qrow, :k]
            source_ix = source_neighbors_ix[:k]
            map_ix = map_neighbors_ix[:k]
            query_overlap[qrow, j] = len(set(source_neighborhood.tolist()) & set(map_neighborhood.tolist())) / k
            trust_penalty[qrow, j] = np.maximum(source_ranks[map_ix] - k, 0).sum()
            continuity_penalty[qrow, j] = np.maximum(map_ranks[source_ix] - k, 0).sum()

    # The registered reference count is the bounded population size. If query
    # IDs are present, exactly that stable ID was excluded from its row.
    population = len(ri)
    query_metric_rows = {}
    for j, k in enumerate(ks):
        denom = float(np.sum(k * (2 * effective_population - 3 * k + 1)))
        trust = (1.0 - 2.0 * trust_penalty[:, j].sum() / denom
                 if qn and denom > 0 else None)
        continuity = (1.0 - 2.0 * continuity_penalty[:, j].sum() / denom
                      if qn and denom > 0 else None)
        qnx = float(query_overlap[:, j].mean()) if qn else None
        rnx_rows = ((effective_population * query_overlap[:, j] - k) /
                    (effective_population - k))
        valid_rnx = effective_population > k
        rnx = float(rnx_rows[valid_rnx].mean()) if valid_rnx.any() else None
        query_metric_rows[str(k)] = {
            "trustworthiness": trust, "continuity": continuity,
            "Q_NX": qnx, "R_NX": rnx,
            "query_mean_neighbor_overlap": qnx,
            "source_boundary_tie_query_fraction": float(np.mean(source_boundary_ties[:, j] > 1)) if qn else None,
            "map_boundary_tie_query_fraction": float(np.mean(map_boundary_ties[:, j] > 1)) if qn else None,
            "source_mean_boundary_tie_count": float(source_boundary_ties[:, j].mean()) if qn else None,
            "map_mean_boundary_tie_count": float(map_boundary_ties[:, j].mean()) if qn else None,
        }
    query_reference_same_set = (len(qi) == len(ri) and np.array_equal(np.sort(qi), np.sort(ri)))
    return {"schema": "benchmark-bounded-geometry-v1", "query_count": int(qn),
            "reference_count": int(population), "query_ids_sha256": _array_sha256(qi),
            "reference_ids_set_sha256": _array_sha256(np.sort(ri)),
            "query_reference_ids_same_set": bool(query_reference_same_set),
            "map_dimensions": int(qm.shape[1]), "source_metric": source_metric,
            "k_values": list(ks), "rank_tie_policy": "distance-then-canonical-stable-ID",
            "source_boundary_tie_counts": source_boundary_ties.tolist(),
            "map_boundary_tie_counts": map_boundary_ties.tolist(),
            "metrics": query_metric_rows}


def _quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"p50": None, "p95": None, "p99": None}
    return {f"p{int(q * 100)}": float(np.quantile(values, q))
            for q in (.5, .95, .99)}


def _average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2 + 1
        start = stop
    return ranks


def _spearman(a, b):
    ra, rb = _average_ranks(a), _average_ranks(b)
    if len(ra) < 2 or np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def growth_stability_diagnostics(coords_2m, ids_2m, coords_4m, ids_4m, *,
                                 pair_count=100_000, seed=20261019):
    """Registered 2M-to-4M similarity-Procrustes growth and distance stability."""
    x, y = np.asarray(coords_2m, dtype=np.float64), np.asarray(coords_4m, dtype=np.float64)
    ix, iy = np.asarray(ids_2m), np.asarray(ids_4m)
    if x.ndim != 2 or y.shape != x.shape or x.shape[1] not in (2, 3):
        raise ValueError("growth coordinates must be matching 2D or 3D arrays")
    if ix.shape != iy.shape or ix.shape != (len(x),) or ix.dtype.kind not in "iu" or iy.dtype.kind not in "iu":
        raise ValueError("growth stable IDs must be aligned integer arrays")
    if not np.array_equal(ix, iy):
        raise ValueError("growth panels must have exactly matching ordered stable IDs")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("growth coordinates must be finite")
    if len(x) < 2 or pair_count <= 0:
        raise ValueError("growth stability needs at least two rows and positive pair_count")
    x_center, y_center = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_center, y - y_center
    u, singular, vt = np.linalg.svd(yc.T @ xc, full_matrices=False)
    rotation = u @ vt  # reflection is allowed and its determinant is reported
    scale_denominator = float(np.sum(yc * yc))
    if scale_denominator == 0:
        raise ValueError("4M coordinates collapse to a point; similarity scale is undefined")
    scale = float(np.sum(singular) / scale_denominator)
    aligned = scale * (yc @ rotation) + x_center
    native_movement = np.linalg.norm(y - x, axis=1)
    aligned_movement = np.linalg.norm(aligned - x, axis=1)
    centroid_radius = np.linalg.norm(xc, axis=1)
    normalizer = float(np.quantile(centroid_radius, .9))
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), size=pair_count)
    j = rng.integers(0, len(x) - 1, size=pair_count)
    j += j >= i
    d2 = np.linalg.norm(x[i] - x[j], axis=1)
    d4 = np.linalg.norm(y[i] - y[j], axis=1)
    return {"schema": "benchmark-growth-stability-v1", "rows": int(len(x)),
            "dimensions": int(x.shape[1]), "ordered_ids_sha256": _array_sha256(ix),
            "alignment": "least-squares similarity Procrustes; translation, orthogonal rotation/reflection, isotropic scale",
            "fitted_scale": scale, "orthogonal_transform_determinant": float(np.linalg.det(rotation)),
            "normalizer_2m_q90_distance_to_centroid": normalizer if normalizer > 0 else None,
            "native_movement": _quantiles(native_movement),
            "aligned_movement": _quantiles(aligned_movement),
            "native_movement_normalized": (_quantiles(native_movement / normalizer)
                                             if normalizer > 0 else None),
            "aligned_movement_normalized": (_quantiles(aligned_movement / normalizer)
                                              if normalizer > 0 else None),
            "distance_spearman": {"pairs": int(pair_count), "seed": int(seed),
                                  "selection": "seeded random distinct row-index endpoints; same pairs in both maps",
                                  "rho_2m_vs_4m": _spearman(d2, d4)}}


def coordinate_collapse_diagnostics(coordinates, vector_digests, stable_ids):
    """Find exact float32 coordinate groups spanning distinct source digests."""
    coords = np.asarray(coordinates)
    digests = np.asarray(vector_digests)
    ids = np.asarray(stable_ids)
    if coords.ndim != 2 or not np.issubdtype(coords.dtype, np.floating):
        raise ValueError("collapse coordinates must be a floating 2D array")
    if not np.isfinite(coords).all():
        raise ValueError("collapse coordinates must be finite")
    if digests.ndim < 1 or len(digests) != len(coords) or ids.shape != (len(coords),):
        raise ValueError("source digests and stable IDs must align with coordinate rows")
    if ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("collapse stable IDs must be integers")
    if digests.ndim == 1:
        digest_rows = digests
    else:
        digest_rows = np.ascontiguousarray(digests).view(np.dtype((np.void, digests.dtype.itemsize * int(np.prod(digests.shape[1:]))))).reshape(-1)
    keys = tuple(coords[:, d] for d in range(coords.shape[1] - 1, -1, -1))
    order = np.lexsort(keys)
    sorted_coords = coords[order]
    changes = np.r_[True, np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1), True]
    boundaries = np.flatnonzero(changes)
    collapsed = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        if end - begin < 2:
            continue
        row_ix = order[begin:end]
        unique_digest_count = len(np.unique(digest_rows[row_ix]))
        if unique_digest_count < 2:
            continue
        collapsed.append({"coordinate": coords[row_ix[0]].astype(np.float32).tolist(),
                          "rows": int(end - begin), "distinct_source_vector_digests": int(unique_digest_count),
                          "stable_ids": np.asarray(ids[row_ix], dtype=np.int64).tolist()})
    return {"schema": "benchmark-coordinate-collapse-v1", "coordinate_dtype": str(coords.dtype),
            "coordinate_rows": int(len(coords)), "collapsed_groups": int(len(collapsed)),
            "affected_rows": int(sum(row["rows"] for row in collapsed)),
        "largest_group": max((row["rows"] for row in collapsed), default=0),
            "definition": "exact coordinate rows with at least two distinct source vector digests",
            "groups": collapsed}


def exact_top15_source_distance_excess(query_source, map_top15_ids, query_ids,
                                       reference_ids, reference_source_rows,
                                       reference_store, source_cutoffs,
                                       source_metric):
    """Measure source-distance excess for saved map top-15 IDs by stable ID.

    Only the selected at-most-15 source vectors per query are gathered from a
    verified store; the full reference vectors are never materialized. Rows in
    ``reference_source_rows`` align with ``reference_ids`` and may be in any
    order. Distances use the same FP32 source arithmetic as exact truth.
    """
    qs = np.asarray(query_source)
    top_ids = np.asarray(map_top15_ids)
    qi, ri = np.asarray(query_ids), np.asarray(reference_ids)
    rr = np.asarray(reference_source_rows)
    cutoffs = np.asarray(source_cutoffs, dtype=np.float32)
    if qs.ndim != 2 or not np.isfinite(qs).all():
        raise ValueError("query source vectors must be finite and two-dimensional")
    if top_ids.ndim != 2 or top_ids.shape[0] != len(qs):
        raise ValueError("saved map top-15 IDs must align with query source rows")
    if qi.shape != (len(qs),) or qi.dtype.kind not in "iu":
        raise ValueError("query stable IDs must align with query source vectors")
    if ri.ndim != 1 or ri.dtype.kind not in "iu" or rr.shape != ri.shape or rr.dtype.kind not in "iu":
        raise ValueError("reference stable IDs and source rows must be aligned integer arrays")
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if cutoffs.shape != (len(qs),) or not np.isfinite(cutoffs).all():
        raise ValueError("source cutoffs must be one finite value per query")
    sorted_pos = np.argsort(ri, kind="stable")
    sorted_ids = ri[sorted_pos]
    result = np.full(top_ids.shape, np.nan, dtype=np.float64)
    valid = top_ids >= 0
    if np.any(valid):
        selected = top_ids[valid].astype(np.int64, copy=False)
        pos = np.searchsorted(sorted_ids, selected)
        if np.any(pos >= len(sorted_ids)) or not np.array_equal(sorted_ids[pos], selected):
            raise ValueError("saved map top-15 stable ID is absent from source reference identity")
        if np.any(selected == np.broadcast_to(qi[:, None], top_ids.shape)[valid]):
            raise ValueError("saved map top-15 contains the query's own stable ID")
        source_rows = rr[sorted_pos[pos]].astype(np.int64, copy=False)
        selected_vectors = np.asarray(reference_store.read_rows(source_rows, dtype=np.float32), dtype=np.float32)
        if selected_vectors.ndim != 2 or not np.isfinite(selected_vectors).all():
            raise ValueError("selected reference source vectors must be finite and two-dimensional")
        cursor = 0
        for qrow in range(len(qs)):
            count = int(valid[qrow].sum())
            if not count:
                continue
            distances = source_distances(qs[qrow], selected_vectors[cursor:cursor + count], source_metric)
            result[qrow, valid[qrow]] = np.maximum(distances.astype(np.float64) - float(cutoffs[qrow]), 0.0)
            cursor += count
        if cursor != len(selected_vectors):
            raise AssertionError("selected source-vector cursor did not consume the gathered rows")
    return result


def bind_registered_diagnostics(result, registration_path, *, diagnostic,
                                panel, artifact_sha256=None):
    """Attach frozen diagnostics-v1 parameters and artifact identities."""
    path = Path(registration_path)
    registration = json.loads(path.read_text())
    if registration.get("schema") != "benchmark-diagnostics-registration-v1":
        raise ValueError("unsupported diagnostics registration")
    bound = dict(result)
    if diagnostic == "bounded_geometry":
        spec = registration["bounded_geometry"]
        if panel != spec["panel"]:
            raise ValueError("bounded geometry panel differs from diagnostics-v1")
        if result.get("query_count") != 4096 or result.get("k_values") != spec["k_values"]:
            raise ValueError("bounded geometry query count/K values differ from diagnostics-v1")
        if result.get("rank_tie_policy") != "distance-then-canonical-stable-ID":
            raise ValueError("bounded geometry tie rule differs from diagnostics-v1")
    elif diagnostic == "growth_stability":
        spec = registration["growth_stability"]
        if panel not in spec["panels"] or result.get("rows") != 4096:
            raise ValueError("growth panel or row count differs from diagnostics-v1")
        pair_spec = spec["distance_spearman"]
        pair_result = result.get("distance_spearman", {})
        if pair_result.get("pairs") != pair_spec["pairs"] or pair_result.get("seed") != pair_spec["seed"]:
            raise ValueError("growth pair sampling differs from diagnostics-v1")
    elif diagnostic == "collapse":
        spec = registration["collapse"]
        if result.get("definition") != "exact coordinate rows with at least two distinct source vector digests":
            raise ValueError("coordinate-collapse rule differs from diagnostics-v1")
    else:
        raise ValueError(f"unsupported registered diagnostic {diagnostic!r}")
    bound["registration_binding"] = {
        "schema": registration["schema"], "diagnostic": diagnostic,
        "panel": panel, "registration_path": str(path.resolve()),
        "registration_sha256": _file_sha256(path),
        "artifact_sha256": dict(artifact_sha256 or {}),
        "test_access": registration.get("test_access", "sealed"),
    }
    return bound
