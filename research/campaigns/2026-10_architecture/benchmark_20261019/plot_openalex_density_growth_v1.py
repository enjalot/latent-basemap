"""Plot accepted OpenAlex density and growth reports without recomputation.

All plotted values are copied from root-accepted JSON reports. This module
performs identity/hash checks and formatting only; it does not read arrays,
refit models, bootstrap, or derive new statistics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DENSITY_SCHEMA = "benchmark-openalex2m-fixed-density-curve-report-v2"
GROWTH_SCHEMA = "benchmark-growth-stability-adapter-result-v2"
EXPECTED_PREFIXES = (1_000_000, 2_000_000, 4_000_000)
EXPECTED_BUDGETS = ("B250", "fraction_0.1pct")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def _load_bound(record: dict, label: str) -> tuple[Path, dict]:
    if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
        raise ValueError(f"missing {label} path/SHA binding")
    path = Path(record["path"]).resolve()
    if not path.is_file() or sha256(path) != record["sha256"]:
        raise ValueError(f"{label} path/SHA mismatch: {path}")
    return path, json.loads(path.read_text())


def load_inputs(density_report: Path, density_closure: Path,
                growth_review: Path) -> dict:
    density_report = Path(density_report).resolve()
    density_closure = Path(density_closure).resolve()
    growth_review = Path(growth_review).resolve()
    closure = json.loads(density_closure.read_text())
    report = json.loads(density_report.read_text())
    if closure.get("status") != "passed" or closure.get("failures"):
        raise ValueError("density report lacks a passed manager execution closure")
    if closure.get("report") != binding(density_report):
        raise ValueError("density execution closure does not bind this exact report")
    if report.get("schema") != DENSITY_SCHEMA or report.get("status") != "complete":
        raise ValueError("unsupported or incomplete density report")
    growth_review_json = json.loads(growth_review.read_text())
    if growth_review_json.get("status") != "passed" or growth_review_json.get("failures"):
        raise ValueError("growth report lacks a passed independent review")
    growth_path, growth = _load_bound(growth_review_json.get("output", {}), "growth report")
    if growth.get("schema") != GROWTH_SCHEMA or growth.get("status") != "complete":
        raise ValueError("unsupported or incomplete growth report")
    if growth.get("dataset_id") != "openalex-denseon" or growth.get("method") != "N2" or growth.get("dimension") != 2:
        raise ValueError("growth report is not the registered OpenAlex N2 comparison")
    if growth.get("training_sizes") != [2_000_000, 4_000_000] or growth.get("sealed_test_values_read") is not False:
        raise ValueError("growth report training sizes or sealed-role scope mismatch")
    unsigned = {k: v for k, v in growth.items() if k != "result_sha256"}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest() != growth.get("result_sha256"):
        raise ValueError("growth report's self-digest is invalid")
    panels = report.get("panels", [])
    if tuple(p.get("prefix_rows") for p in panels) != EXPECTED_PREFIXES:
        raise ValueError("density report does not have exact ordered 1M/2M/4M prefixes")
    for panel in panels:
        if panel.get("reference_panel") != f"proj_4m_prefix_{panel['prefix_rows']}":
            raise ValueError("density panel is not the registered projected-only prefix")
        if panel.get("truth_identity_sha256") is None:
            raise ValueError("density prefix lacks its separate exact truth identity")
        budgets = panel.get("budgets", {})
        if not set(EXPECTED_BUDGETS).issubset(budgets):
            raise ValueError("density panel lacks B250 or fixed 0.1% budget")
        for label in EXPECTED_BUDGETS:
            item = budgets[label]
            ci = item.get("ci95_percentile")
            if (item.get("query_count") != 4096 or item.get("bootstrap_replicates") != 2000
                    or item.get("seed") != 20261019 or not isinstance(ci, list) or len(ci) != 2
                    or not (0 <= ci[0] <= item.get("mean_recall", -1) <= ci[1] <= 1)):
                raise ValueError(f"invalid accepted density estimate for {label}")
    if set(growth.get("panels", {})) != {"dev_queries", "fitted_train_prefix4096"}:
        raise ValueError("growth report lacks its exact dev/fitted panels")
    return {
        "density_report": report,
        "density_closure": closure,
        "density_report_binding": binding(density_report),
        "density_closure_binding": binding(density_closure),
        "growth_report": growth,
        "growth_report_binding": binding(growth_path),
        "growth_review": growth_review_json,
        "growth_review_binding": binding(growth_review),
    }


def render(inputs: dict, output_dir: Path) -> dict:
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    density = inputs["density_report"]
    growth = inputs["growth_report"]
    prefixes = [p["prefix_rows"] for p in density["panels"]]
    x = np.asarray(prefixes, dtype=np.float64) / 1_000_000
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colors = {"B250": "#0072B2", "fraction_0.1pct": "#D55E00"}
    titles = {"B250": "Fixed budget: B = 250", "fraction_0.1pct": "Fixed fraction: 0.1%"}
    for ax, label in zip(axs[0], EXPECTED_BUDGETS, strict=True):
        means = [p["budgets"][label]["mean_recall"] for p in density["panels"]]
        cis = [p["budgets"][label]["ci95_percentile"] for p in density["panels"]]
        actual = [int(p["budgets"][label]["mean_actual_budget"]) for p in density["panels"]]
        yerr = np.asarray([[m - ci[0] for m, ci in zip(means, cis)],
                           [ci[1] - m for m, ci in zip(means, cis)]])
        ax.errorbar(x, means, yerr=yerr, marker="o", color=colors[label], capsize=4, linewidth=1.8)
        ax.set_title(titles[label])
        ax.set_xticks(x, [f"{n}M\nB={b:,}" for n, b in zip((1, 2, 4), actual, strict=True)])
        ax.set_xlabel("Projected-only reference prefix size")
        ax.set_ylabel("Conditional mean recall")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axs[0, 0].text(0.02, 0.02, "2M-trained N2 model; a separate exact truth per prefix",
                   transform=axs[0, 0].transAxes, fontsize=8, va="bottom")
    names = ("Dev queries", "Fitted train prefix")
    gx = np.arange(2)
    rho = [growth["panels"][key]["distance_spearman"]["rho_2m_vs_4m"]
           for key in ("dev_queries", "fitted_train_prefix4096")]
    axs[1, 0].plot(gx, rho, marker="o", color="#009E73", linewidth=1.8)
    axs[1, 0].set_xticks(gx, names)
    axs[1, 0].set_ylim(0, 1)
    axs[1, 0].set_ylabel("Distance-rank Spearman ρ")
    axs[1, 0].set_title("Growth: 2M map vs 4M map")
    axs[1, 0].grid(alpha=0.25)
    axs[1, 1].set_title("Aligned movement, normalized by 2M radius")
    qlabels = ("p50", "p95", "p99")
    width = 0.23
    for i, q in enumerate(qlabels):
        vals = [growth["panels"][key]["aligned_movement_normalized"][q]
                for key in ("dev_queries", "fitted_train_prefix4096")]
        axs[1, 1].bar(gx + (i - 1) * width, vals, width=width,
                      label=q, color=("#56B4E9", "#E69F00", "#CC79A7")[i])
    axs[1, 1].set_xticks(gx, names)
    axs[1, 1].set_ylabel("Normalized movement quantile")
    axs[1, 1].legend(frameon=False, ncol=3)
    axs[1, 1].grid(axis="y", alpha=0.25)
    fig.suptitle("OpenAlex N2: density and map growth are separate diagnostics", fontsize=14)
    fig.text(0.5, -0.02,
             "Density bars show pointwise 95% conditional intervals for one fixed 2M model. "
             "Growth compares separately trained maps (15k vs 30k successful updates); descriptive, not causal. "
             "No uncertainty interval is registered for growth.", ha="center", fontsize=8)
    svg = output_dir / "openalex-n2-density-growth-v1.svg"
    png = output_dir / "openalex-n2-density-growth-v1.png"
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    provenance = {
        "schema": "openalex-density-growth-figure-provenance-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {k: inputs[k] for k in ("density_report_binding", "density_closure_binding",
                                          "growth_report_binding", "growth_review_binding")},
        "density_model": "one fixed OpenAlex N2 model trained on 2M rows",
        "density_reference_prefixes": [
            {"prefix_rows": p["prefix_rows"], "truth_identity_sha256": p["truth_identity_sha256"],
             "budgets": {label: {"actual_budget": p["budgets"][label]["mean_actual_budget"],
                                 "mean_recall": p["budgets"][label]["mean_recall"],
                                 "pointwise_ci95": p["budgets"][label]["ci95_percentile"]}
                         for label in EXPECTED_BUDGETS}}
            for p in density["panels"]],
        "density_uncertainty": density["uncertainty"],
        "growth_training_doses": {"2m": 15000, "4m": 30000},
        "growth_panels": {k: {"distance_spearman": v["distance_spearman"],
                               "aligned_movement_normalized": v["aligned_movement_normalized"]}
                          for k, v in growth["panels"].items()},
        "interpretation": "The density curve uses separate exact truth for each projected-only prefix. Growth compares separate fitted maps and is descriptive, not a causal training-size effect or seed-variance estimate.",
        "plotter": binding(Path(__file__)),
        "artifacts": {"svg": binding(svg), "png": binding(png)},
    }
    prov = output_dir / "provenance.json"
    prov.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--density-report", required=True)
    p.add_argument("--density-closure", required=True)
    p.add_argument("--growth-review", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    inputs = load_inputs(Path(a.density_report), Path(a.density_closure), Path(a.growth_review))
    result = render(inputs, Path(a.output_dir))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
