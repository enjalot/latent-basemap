"""Plot a root-admitted accepted-results export without reading score arrays.

The plot is descriptive: it copies B250 means and already accepted pooled
pointwise intervals. Missing means and intervals are shown explicitly.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = (
    "openalex-denseon", "monet-clip", "monet-dino-full", "monet-dino-pca768",
    "jina-multilingual", "jina-fineweb-en", "minilm-mix", "minilm-wikipedia-en",
)
METHODS = ("N2", "U2-d", "U2-n60")
REFERENCES = (
    ("ref_train_2m", "Train", 2_000_000),
    ("ref_heldout_1000000", "Held out", 1_000_000),
    ("train_union_proj_3x_2m", "Train + projection", 6_000_000),
)
REFERENCE_ALIASES = {
    "ref_train_2m": "ref_train_2m",
    "ref-train-2m": "ref_train_2m",
    "ref_heldout_1000000": "ref_heldout_1000000",
    "ref-heldout-1m": "ref_heldout_1000000",
    "train_union_proj_3x_2m": "train_union_proj_3x_2m",
    "train-union-proj-3x-2m": "train_union_proj_3x_2m",
}
COLORS = {"N2": "#0072B2", "U2-d": "#D55E00", "U2-n60": "#009E73"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _bound(ref: dict[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(ref, dict) or set(("path", "sha256")) - set(ref):
        raise ValueError(f"admission lacks a complete {label} binding")
    path = Path(ref["path"])
    if not path.is_file() or sha256_file(path) != ref["sha256"]:
        raise ValueError(f"{label} hash mismatch: {path}")
    return read_json(path)


def load_admitted_export(export_path: Path, admission_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    admission = read_json(admission_path)
    if admission.get("schema") != "manager-accepted-export-publication-admission-v1":
        raise ValueError("unsupported publication-admission schema")
    if admission.get("status") != "passed" or admission.get("failures"):
        raise ValueError("accepted-results export lacks a passed root admission")
    if _bound(admission.get("copy_review", {}), "copy review").get("status") != "passed":
        raise ValueError("accepted-results copy review did not pass")
    export_abs = Path(export_path).resolve()
    export_sha = sha256_file(export_abs)
    approved = [item for item in admission.get("artifacts", [])
                if Path(item.get("path", "")).resolve() == export_abs]
    if len(approved) != 1 or approved[0].get("sha256") != export_sha:
        raise ValueError("export path/SHA is not uniquely listed in the root admission")
    export = read_json(export_abs)
    if export.get("schema") not in {
            "latent-basemap-accepted-results-export-v7",
            "latent-basemap-accepted-results-export-v8",
    }:
        raise ValueError("unsupported admitted export schema")
    snapshot = export.get("source_snapshot", {})
    if snapshot.get("sha256") != admission.get("source_snapshot", {}).get("sha256"):
        raise ValueError("export board snapshot differs from admission")
    if export.get("registration", {}).get("registered_cells") != 88:
        raise ValueError("unexpected registered matrix size")
    return export, admission


def canonical_reference(value: str) -> str:
    try:
        return REFERENCE_ALIASES[value]
    except KeyError as exc:
        raise ValueError(f"unregistered reference alias: {value!r}") from exc


def _same_value(left: dict[str, Any], right: dict[str, Any]) -> bool:
    fields = ("mean_recall", "reference_count", "budget_value", "dimension")
    return all(left.get(field) == right.get(field) for field in fields)


def build_lookup(export: dict[str, Any]) -> tuple[
        dict[tuple[str, str, str, str], dict[str, Any]],
        dict[tuple[str, str, str, str], tuple[float, float, str]], dict[str, Any]]:
    rows: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    aliases: dict[str, set[str]] = {}
    for row in export.get("score_rows", []):
        if row.get("training_rows") != 2_000_000 or row.get("budget_label") != "B250":
            continue
        panel_kind = row.get("panel_kind")
        query_role = row.get("query_role")
        if panel_kind == "public" and query_role == "dev_queries":
            view = "development"
        elif panel_kind == "test" and query_role == "test_queries":
            view = "held_out"
        else:
            continue
        if row.get("method") not in METHODS or row.get("dataset") not in DATASETS:
            continue
        original_ref = row.get("reference_panel")
        reference = canonical_reference(original_ref)
        expected_count = dict((name, count) for name, _, count in REFERENCES)[reference]
        if row.get("reference_count") != expected_count:
            raise ValueError(f"reference count conflicts for {original_ref}: {row.get('reference_count')} != {expected_count}")
        key = (view, row["dataset"], reference, row["method"])
        aliases.setdefault("|".join(key), set()).add(original_ref)
        prior = rows.get(key)
        if prior and not _same_value(prior, row):
            raise ValueError(f"conflicting score aliases for {key}: {prior} vs {row}")
        rows[key] = row

    intervals: dict[tuple[str, str, str, str], tuple[float, float, str]] = {}
    interval_aliases: dict[str, set[str]] = {}
    for row in export.get("accepted_report_intervals", []):
        if row.get("training_rows") != 2_000_000 or row.get("budget_label") != "B250":
            continue
        if row.get("metric") != "absolute_mean_recall":
            continue
        if row.get("cohort_dimension") != "pooled" or row.get("cohort") != "__all__":
            continue
        if row.get("method") not in METHODS or row.get("dataset") not in DATASETS:
            continue
        query_role = row.get("query_role")
        if query_role == "dev_queries":
            view = "development"
        elif query_role == "test_queries":
            view = "held_out"
        else:
            continue
        original_ref = row.get("reference_panel")
        reference = canonical_reference(original_ref)
        key = (view, row["dataset"], reference, row["method"])
        interval = (float(row["lower"]), float(row["upper"]), str(row.get("report_sha256", "")))
        if key in intervals and intervals[key] != interval:
            raise ValueError(f"conflicting accepted interval aliases for {key}")
        intervals[key] = interval
        interval_aliases.setdefault("|".join(key), set()).add(original_ref)
    orphan_intervals = sorted(set(intervals) - set(rows))
    if orphan_intervals:
        raise ValueError(f"accepted intervals have no matching B250 score rows: {orphan_intervals[:5]}")
    return rows, intervals, {
        "score_reference_aliases": {key: sorted(values) for key, values in aliases.items()},
        "interval_reference_aliases": {key: sorted(values) for key, values in interval_aliases.items()},
        "score_row_count": len(rows),
        "interval_count": len(intervals),
    }


def _view_figure(view: str, rows: dict[tuple[str, str, str, str], dict[str, Any]],
                 intervals: dict[tuple[str, str, str, str], tuple[float, float, str]],
                 snapshot_date: str):
    fig, axes = plt.subplots(len(DATASETS), len(REFERENCES), figsize=(16.8, 22.0),
                             sharex=True, sharey=True, constrained_layout=False)
    view_title = "Development queries" if view == "development" else "Held-out test queries"
    for ri, dataset in enumerate(DATASETS):
        for ci, (reference, ref_title, ref_count) in enumerate(REFERENCES):
            ax = axes[ri, ci]
            ax.set_ylim(0, 1)
            ax.set_xlim(-0.45, 2.45)
            ax.grid(axis="y", color="#dddddd", linewidth=0.55)
            ax.set_axisbelow(True)
            for mi, method in enumerate(METHODS):
                key = (view, dataset, reference, method)
                row = rows.get(key)
                ci_data = intervals.get(key)
                if row is None:
                    ax.scatter([mi], [0.035], marker="x", s=30, color="#888888", linewidths=1.2)
                    ax.text(mi, 0.08, "unavailable", rotation=90, ha="center", va="bottom",
                            fontsize=6.4, color="#666666")
                    continue
                y = float(row["mean_recall"])
                if not 0 <= y <= 1:
                    raise ValueError(f"recall outside [0,1] for {key}: {y}")
                if ci_data is not None:
                    lower, upper, _ = ci_data
                    if not (0 <= lower <= upper <= 1):
                        raise ValueError(f"invalid exported interval for {key}")
                    ax.vlines(mi, lower, upper, color=COLORS[method], linewidth=1.0, zorder=3)
                    ax.hlines([lower, upper], mi - 0.055, mi + 0.055,
                              color=COLORS[method], linewidth=1.0, zorder=3)
                    ax.scatter([mi], [y], s=23, marker="o", color=COLORS[method], zorder=4)
                else:
                    ax.scatter([mi], [y], s=23, marker="o", facecolors="none",
                               edgecolors=COLORS[method], linewidths=1.3, zorder=4)
            if ri == 0:
                ax.set_title(f"{ref_title}\nN={ref_count:,}", fontsize=10, weight="semibold")
            if ci == 0:
                ax.set_ylabel(f"{dataset}\nRecall", fontsize=9)
            if ri == len(DATASETS) - 1:
                ax.set_xticks(range(len(METHODS)), METHODS, fontsize=8)
            if ci == len(REFERENCES) - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(dataset, fontsize=8, color="#666666")
    handles = [
        plt.Line2D([], [], color=COLORS[m], marker="o", linestyle="none", label=m)
        for m in METHODS
    ]
    handles.extend([
        plt.Line2D([], [], color="#444444", marker="o", linestyle="-", label="score + accepted 95% CI"),
        plt.Line2D([], [], color="#444444", marker="o", markerfacecolor="none", linestyle="none",
                   label="score; interval unavailable"),
        plt.Line2D([], [], color="#888888", marker="x", linestyle="none", label="score unavailable"),
    ])
    fig.suptitle(f"2M benchmark — B250 recall — {view_title}\n"
                 f"Fixed order: N2, U2-d, U2-n60 · export snapshot {snapshot_date}",
                 fontsize=15, weight="semibold", y=0.99)
    fig.subplots_adjust(left=0.12, right=0.91, top=0.91, bottom=0.075,
                        hspace=0.20, wspace=0.08)
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.037), fontsize=8)
    fig.text(0.5, 0.008,
             "Intervals are exported pointwise 95% intervals conditional on fitted models and fixed references. "
             "Unavailable values are shown explicitly; no values were recomputed.",
             ha="center", va="top", fontsize=8, color="#444444")
    return fig


def generate(export_path: Path, admission_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite plot directory: {output_dir}")
    export, admission = load_admitted_export(export_path, admission_path)
    rows, intervals, aliases = build_lookup(export)
    snapshot_path = export.get("source_snapshot", {}).get("path", "")
    date_match = re.search(r"(20\d{2}-\d{2}-\d{2})", snapshot_path)
    snapshot_date = date_match.group(1) if date_match else "2026-10-20"
    output_dir.mkdir(parents=True)
    outputs = {}
    for view in ("development", "held_out"):
        view_intervals = {key: value for key, value in intervals.items() if key[0] == view}
        fig = _view_figure(view, rows, view_intervals, snapshot_date)
        for ext in ("svg", "png"):
            out = output_dir / f"accepted-2m-B250-{view}.{ext}"
            fig.savefig(out, format=ext, dpi=180 if ext == "png" else None,
                        bbox_inches="tight", metadata={"Date": "2026-10-20"})
            outputs[out.name] = {"path": str(out), "sha256": sha256_file(out)}
        plt.close(fig)
    provenance = {
        "schema": "accepted-results-plot-provenance-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_export": {"path": str(Path(export_path).resolve()), "sha256": sha256_file(export_path)},
        "root_admission": {"path": str(Path(admission_path).resolve()), "sha256": sha256_file(admission_path)},
        "export_schema": export["schema"], "source_board_snapshot": export["source_snapshot"],
        "snapshot_date": snapshot_date, "training_rows": 2_000_000, "budget": "B250",
        "views": {"development": "dev_queries", "held_out": "test_queries"},
        "datasets_in_registered_order": list(DATASETS), "methods_in_registered_order": list(METHODS),
        "references_in_registered_order": [
            {"reference_panel": name, "label": label, "reference_count": count}
            for name, label, count in REFERENCES],
        "score_row_count": aliases["score_row_count"], "interval_count": aliases["interval_count"],
        "aliases": aliases, "outputs": outputs,
        "interval_note": "Accepted pointwise 95% intervals are conditional on the fitted method and fixed reference population; unavailable intervals are shown without bars.",
        "no_score_array_or_vector_reads": True,
    }
    provenance_path = output_dir / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return provenance


def _iter_intervals(export: dict[str, Any], view: str):
    role = "dev_queries" if view == "development" else "test_queries"
    for row in export.get("accepted_report_intervals", []):
        if (row.get("training_rows") == 2_000_000 and row.get("budget_label") == "B250"
                and row.get("metric") == "absolute_mean_recall"
                and row.get("cohort_dimension") == "pooled" and row.get("cohort") == "__all__"
                and row.get("query_role") == role and row.get("method") in METHODS
                and row.get("dataset") in DATASETS):
            yield (view, row["dataset"], canonical_reference(row["reference_panel"]), row["method"]), row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    value = generate(args.export, args.admission, args.out_dir)
    print(json.dumps({"schema": value["schema"], "output_directory": str(args.out_dir.resolve()),
                      "score_row_count": value["score_row_count"],
                      "interval_count": value["interval_count"]}, sort_keys=True))


if __name__ == "__main__":
    main()
