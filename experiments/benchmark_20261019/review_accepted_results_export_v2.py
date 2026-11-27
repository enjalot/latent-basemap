"""Independently check exported aggregates against accepted JSON evidence.

No score arrays or source-vector values are opened. This validates copying and
coverage, not the already-reviewed numerical estimators.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


LABELS = {"B15", "B250", "B2000", "fraction_0.01pct", "fraction_0.1pct", "fraction_1pct"}
CACHE = {}


def bound(path, digest=None):
    path = str(Path(path).resolve())
    if path not in CACHE:
        raw = Path(path).read_bytes()
        CACHE[path] = (hashlib.sha256(raw).hexdigest(), json.loads(raw))
    actual, value = CACHE[path]
    assert digest is None or actual == digest, path
    return value


def ref(item):
    return bound(item["path"], item["sha256"])


def binding(path):
    bound(path)
    path = str(Path(path).resolve())
    return {"path": path, "sha256": CACHE[path][0]}


def cellkey(item):
    return item["dataset"], item["training_rows"], item["method"]


def panelkey(item):
    return (*cellkey(item), item["query_role"], item["reference_panel"])


def clean_pass(value):
    assert value["status"] == "passed" and not value.get("failures")


def interval_matches(row, report):
    target = [row["lower"], row["upper"]]
    label = row["budget_label"]
    if row["source"] in ("accepted_test_report", "accepted_test_cohort_report"):
        pooled = row["source"] == "accepted_test_report"
        assert pooled == (row["cohort_dimension"] == "pooled" and row["cohort"] == "__all__")
        if row["metric"] == "absolute_mean_recall":
            assert (report["dataset_id"], report["training_rows"], report["method"],
                    report["query_role"], report["reference_panel"]) == panelkey(row)
            if pooled:
                stat = report["budgets"][label]
                actual = (stat.get("absolute_recall_ci95_family_bootstrap") or
                          stat.get("uncertainty", {}).get("interval") or stat.get("ci95_percentile"))
            else:
                assert report["cohort_dimension"] == row["cohort_dimension"]
                cohorts = [c for c in report["cohorts"] if c["cohort"] == row["cohort"]]
                assert len(cohorts) == 1 and cohorts[0]["status"] == "scored"
                actual = cohorts[0]["absolute_recall_ci95_family_bootstrap"][label]
            assert actual == target
        else:
            assert row["metric"] == "paired_difference_percentage_points"
            assert row["method"] == row["comparison_method_a"]
            budgets = {"B15": 15, "B250": 250, "B2000": 2000,
                       "fraction_0.01pct": .0001, "fraction_0.1pct": .001, "fraction_1pct": .01}
            matches = [p for p in report if
                       (p["method_a"], p["method_b"], p["query_role"], p["reference_panel"],
                        p["training_rows"], p["budget"]) ==
                       (row["comparison_method_a"], row["comparison_method_b"], row["query_role"],
                        row["reference_panel"], row["training_rows"], budgets[label])]
            assert len(matches) == 1
            if pooled:
                actual = matches[0]["paired_difference_percentage_points"]["ci95_percentile"]
            else:
                cohorts = [c for c in matches[0]["cohort_comparisons"] if c["cohort"] == row["cohort"]]
                assert len(cohorts) == 1 and cohorts[0]["status"] == "scored"
                actual = cohorts[0]["effect"]["paired_difference_percentage_points"]["ci95_percentile"]
            assert actual == target
        return
    assert row["source"] == "accepted_development_report"
    matches = []
    for result in report["comparison_results"]:
        if (result["query_role"], result["reference_panel"]) != (row["query_role"], row["reference_panel"]):
            continue
        detail = result["report"]
        if row["metric"] == "absolute_mean_recall":
            for method, side in [(result["candidate"], "method_a_absolute"), (result["control"], "method_b_absolute")]:
                if method == row["method"]:
                    if row["cohort_dimension"] == "pooled":
                        assert row["cohort"] == "__all__"
                        matches.append(detail[side]["budgets"][label]["absolute_mean_ci95_percentile"])
                    elif result["cohort_dimension"] == row["cohort_dimension"]:
                        for cohort in detail[side]["cohorts"]:
                            if cohort["cohort"] == row["cohort"] and cohort["status"] == "scored":
                                matches.append(cohort["absolute_budget_intervals"][label]["ci95_percentile"])
        else:
            assert row["metric"] == "paired_difference_percentage_points"
            if result["candidate"] != row["method"]:
                continue
            if row["cohort"] != "__all__" and result["cohort_dimension"] != row["cohort_dimension"]:
                continue
            for paired in detail["paired_comparisons"]:
                if (paired["registered_budget"]["score_label"], paired["method_a"], paired["method_b"]) != (
                        label, row["comparison_method_a"], row["comparison_method_b"]):
                    continue
                if row["cohort"] == "__all__":
                    assert row["cohort_dimension"] == "pooled"
                    matches.append(paired["paired_difference_percentage_points"]["ci95_percentile"])
                else:
                    for cohort in paired["cohort_comparisons"]:
                        if cohort["cohort"] == row["cohort"] and cohort["status"] == "scored":
                            matches.append(cohort["effect"]["paired_difference_percentage_points"]["ci95_percentile"])
    assert matches and all(value == target for value in matches), row


def test_report_bound(row, closure, numerical, report_binding):
    """Join exact completion bindings independently of exporter compatibility code."""
    review = ref(numerical)
    clean_pass(review)
    reviewed = [x["completion"] for x in review["reports"] if x.get("status", "passed") == "passed"]
    if "reports" in closure:
        completions = [x["completion"] for x in closure["reports"] if x["numerical_review"] == numerical]
    else:
        assert numerical in closure["numerical_reviews"]
        completions = closure["completions"]
    matches = []
    for record in completions:
        if record not in reviewed:
            continue
        completion = ref(record)
        assert completion["status"] == "complete"
        if (completion["dataset_id"], completion["training_rows"]) != (row["dataset"], row["training_rows"]):
            continue
        artifacts = list(completion.get("scores", {}).values()) + list(completion.get("reports", {}).values())
        if "paired_comparisons_path" in completion:
            artifacts.append({"path": completion["paired_comparisons_path"],
                              "sha256": completion["paired_comparisons_sha256"]})
        if "paired_cohort_comparisons" in completion:
            artifacts.append(completion["paired_cohort_comparisons"])
        if report_binding in artifacts:
            if row["source"] == "accepted_test_cohort_report":
                assert completion["schema"] == "benchmark-test-cohort-report-completion-v1"
                assert completion["cohort_dimension"] == row["cohort_dimension"]
            else:
                assert completion["schema"] == "benchmark-test-report-completion-v1"
            matches.append(record)
    assert len(matches) == 1, (report_binding, matches)


def check_csv(path, rows):
    with Path(path).open(newline="") as stream:
        actual = list(csv.DictReader(stream))
    assert len(actual) == len(rows)
    fields = set().union(*(row.keys() for row in rows))
    for saved, source in zip(actual, rows, strict=True):
        assert set(saved) == fields
        expected = {}
        for key in fields:
            value = source.get(key)
            expected[key] = (json.dumps(value, sort_keys=True, separators=(",", ":"))
                             if isinstance(value, (dict, list)) else "" if value is None else str(value))
        assert saved == expected


def review(path, expected_panels):
    export = bound(path)
    snapshot = ref(export["source_snapshot"])
    assert ref(export["source_snapshot"]["captured_copy"]) == snapshot
    registration = ref(export["registration"])
    registered = {(c["dataset"], c["training_size"], c["method"]) for c in registration["cells"]}
    cells = {(c["dataset"], c["size"], c["method"]): c for c in snapshot["cells"]}
    assert len(registered) == len(cells) == len(registration["cells"]) == len(snapshot["cells"]) == 88
    assert registered == set(cells) == {cellkey(c) for c in export["matrix"]["cells"]}
    evidence = {}
    unavailable = 0
    for item in export["evidence_inventory"]:
        summary = ref(item["summary"])
        identity = summary["comparison_identity"]
        key = (summary["identity"]["config"]["user"]["dataset_id"], identity["training_rows"],
               identity["method"], identity["query_role"], identity["reference_panel"])
        assert key not in evidence and key[:3] == cellkey(item)
        closure = ref(item["execution_closure"])
        clean_pass(closure)
        assert item["execution_closure"]["path"] in cells[key[:3]].values()
        assert len([p for p in closure["panels"] if p["summary"] == item["summary"]]) == 1
        evidence[key] = summary
        unavailable += any(b.get("kind") == "score_array_inventory" and b.get("availability") == "unavailable"
                           for b in item["coordinate_arithmetic_and_array_bindings"])
    assert len(evidence) == expected_panels
    seen = set()
    counts = defaultdict(set)
    budget_map = {
        "mean_recall": "mean_recall",
        "mean_conditional_recall_query_mean": "mean_conditional_recall_query_mean",
        "mean_conditional_recall_mass_weighted": "mean_conditional_recall_mass_weighted",
        "mean_requested_budget_over_full_reference_count": "mean_requested_B_over_full_reference_count",
        "mean_actual_budget_over_eligible_reference_count": "mean_actual_B_over_eligible_reference_count",
    }
    for row in export["score_rows"]:
        key = panelkey(row)
        label = row["budget_label"]
        assert (key, label) not in seen and label in LABELS
        seen.add((key, label)); counts[key].add(label)
        summary = evidence[key]; identity = summary["comparison_identity"]
        assert row["dimension"] == identity["map_dimensions"]
        assert row["reference_count"] == identity["reference_count"]
        assert row["panel_kind"] == ("test" if row["query_role"] == "test_queries" else "public")
        assert row["claim_scope"] == ("pilot_only" if row["training_rows"] == 524288 else "registered_size")
        assert row["queries"] == summary["score"]["queries"] == 4096
        assert row["overall_mean_coverage"] == summary["score"]["mean_coverage"]
        assert row["mean_excluded_mass"] == summary["score"]["mean_excluded_mass"]
        for exported, original in budget_map.items():
            value = row[exported]
            assert value == summary["score"]["budgets"][label][original]
            assert isinstance(value, (float, int)) and math.isfinite(value) and value >= 0
        assert row["mean_recall"] <= 1
    assert set(counts) == set(evidence) and all(labels == LABELS for labels in counts.values())
    assert len(export["score_rows"]) == expected_panels * 6
    per_cell = Counter((key[:3], "test" if key[3] == "test_queries" else "public") for key in evidence)
    for (key, kind), count in per_cell.items():
        assert count == (3 if kind == "test" else 6), (key, kind, count)
    for key in registered:
        if key[1] == 524288:
            assert per_cell[key, "public"] == 6 and per_cell[key, "test"] == 3
    interval_seen = set(); absolute_keys = set()
    for row in export["accepted_report_intervals"]:
        assert row["budget_label"] in LABELS and row["lower"] <= row["upper"]
        assert all(math.isfinite(row[k]) for k in ("lower", "upper"))
        lo, hi = (0, 1) if row["metric"] == "absolute_mean_recall" else (-100, 100)
        assert lo <= row["lower"] <= row["upper"] <= hi
        rp = row["root_review_path"]; rr = bound(rp, row["root_review_sha256"]); clean_pass(rr)
        assert rp in cells[cellkey(row)].values()
        report_binding = {"path": row["report_path"], "sha256": row["report_sha256"]}
        report = ref(report_binding)
        if row["source"] == "accepted_development_report":
            assert rr["report"] == report_binding
        else:
            numerical = {"path": row["numerical_review_path"], "sha256": row["numerical_review_sha256"]}
            test_report_bound(row, rr, numerical, report_binding)
        interval_matches(row, report)
        ident = tuple(row.get(k) for k in ("source", "dataset", "training_rows", "method", "query_role",
            "reference_panel", "budget_label", "metric", "comparison_method_a", "comparison_method_b",
            "cohort_dimension", "cohort", "report_sha256", "root_review_sha256", "numerical_review_sha256"))
        assert ident not in interval_seen
        interval_seen.add(ident)
        if row["metric"] == "absolute_mean_recall" and row["cohort_dimension"] == "pooled" and row["cohort"] == "__all__":
            absolute_keys.add((panelkey(row), row["budget_label"]))
    for row in export["score_rows"]:
        assert row["accepted_interval_available"] == ((panelkey(row), row["budget_label"]) in absolute_keys)
    folder = Path(path).parent
    check_csv(folder/"accepted-scores.csv", export["score_rows"])
    check_csv(folder/"accepted-report-intervals.csv", export["accepted_report_intervals"])
    assert bound(folder/"evidence-inventory.json")["panels"] == export["evidence_inventory"]
    assert bound(folder/"matrix-status.json")["cells"] == export["matrix"]["cells"]
    return {"status": "passed", "failures": [], "schema": "manager-accepted-export-copy-review-v2",
            "export": binding(path), "reviewer": {"path": str(Path(__file__).resolve()),
              "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            "source_snapshot": export["source_snapshot"], "registered_cells": 88,
            "panels": expected_panels, "score_rows": len(export["score_rows"]),
            "interval_rows": len(export["accepted_report_intervals"]),
            "pilot_panels": sum(key[1] == 524288 for key in evidence),
            "panels_with_unavailable_array_digest_inventory": unavailable,
            "source_or_score_arrays_read": False,
            "scope": "Exact accepted summary/report value copying, interval identities, six-budget and panel coverage, CSV equality, snapshot and evidence joins. Intervals cover only exported accepted report schemas; omitted intervals remain unavailable."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--expected-panels", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    result = review(args.export, args.expected_panels)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "panels": result["panels"], "score_rows": result["score_rows"]}))
