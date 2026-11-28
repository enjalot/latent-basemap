import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import plot_openalex_density_growth_v1 as plotter


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
DENSITY = ROOT / "reports/density-curve/openalex-N2-2m-curve-v2/report.json"
CLOSURE = ROOT / "reports/density-curve/openalex-N2-2m-curve-v2/manager-execution-closure-v1.json"
GROWTH_REVIEW = ROOT / "reports/openalex-N2-2m-to-4m-growth-manager-review-v1.json"


def test_actual_accepted_inputs_bind_fixed_density_and_growth_reports():
    inputs = plotter.load_inputs(DENSITY, CLOSURE, GROWTH_REVIEW)
    assert [p["prefix_rows"] for p in inputs["density_report"]["panels"]] == [1_000_000, 2_000_000, 4_000_000]
    assert inputs["growth_report"]["training_sizes"] == [2_000_000, 4_000_000]
    assert inputs["growth_report"]["panels"]["dev_queries"]["distance_spearman"]["rho_2m_vs_4m"] == pytest.approx(0.9256094165)


def test_report_binding_conflict_is_rejected(tmp_path):
    closure = json.loads(CLOSURE.read_text())
    closure["report"]["sha256"] = "0" * 64
    bad = tmp_path / "bad-closure.json"
    bad.write_text(json.dumps(closure))
    with pytest.raises(ValueError, match="does not bind this exact report"):
        plotter.load_inputs(DENSITY, bad, GROWTH_REVIEW)


def test_render_uses_accepted_values_and_refuses_overwrite(tmp_path):
    inputs = plotter.load_inputs(DENSITY, CLOSURE, GROWTH_REVIEW)
    out = tmp_path / "figure"
    provenance = plotter.render(inputs, out)
    assert (out / "openalex-n2-density-growth-v1.svg").is_file()
    assert (out / "openalex-n2-density-growth-v1.png").is_file()
    actual = json.loads((out / "provenance.json").read_text())
    assert actual["density_reference_prefixes"][2]["budgets"]["fraction_0.1pct"]["actual_budget"] == 4000
    assert actual["growth_panels"]["fitted_train_prefix4096"]["distance_spearman"]["rho_2m_vs_4m"] == pytest.approx(0.9272272311)
    assert provenance["inputs"]["density_closure_binding"]["sha256"] == plotter.sha256(CLOSURE)
    with pytest.raises(FileExistsError):
        plotter.render(inputs, out)
