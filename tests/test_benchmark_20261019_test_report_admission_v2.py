import pytest
from experiments.benchmark_20261019.review_test_report_admission_v2 import (
    _expected_panels, _validate_score_grid,
)


def grid(rows):
    return [{'method': method, 'reference_panel': panel}
            for method in ('N2', 'U2-d', 'U2-n60')
            for panel in _expected_panels(rows)]


def test_real_openalex_2m_report_grid_is_exact_nine_panels():
    entries = grid(2_000_000)
    assert len(_validate_score_grid(2_000_000, entries, {'N2', 'U2-d', 'U2-n60'})) == 9
    assert {x['reference_panel'] for x in entries} == {
        'ref_train_2m', 'ref_heldout_1000000', 'train_union_proj_3x_2m'}


def test_wrong_panel_set_rejected_for_2m():
    entries = grid(2_000_000)
    entries[0]['reference_panel'] = 'train_union_proj_3x'
    with pytest.raises(ValueError, match='exactly the registered'):
        _validate_score_grid(2_000_000, entries, {'N2', 'U2-d', 'U2-n60'})


def test_wrong_training_size_rejected():
    with pytest.raises(ValueError, match='unregistered test report training size'):
        _expected_panels(4_000_000)


def test_missing_method_panel_rejected():
    entries = grid(2_000_000)[:-1]
    with pytest.raises(ValueError, match='exactly the registered'):
        _validate_score_grid(2_000_000, entries, {'N2', 'U2-d', 'U2-n60'})


def test_staged_openalex_request_binds_nine_expected_panels():
    import json
    from pathlib import Path
    spec = json.loads(Path(
        '/data2/latent-basemap-research/benchmark-20261019/reports/test-reports/'
        'openalex-denseon-2m-pooled-v1/openalex-denseon-2m-test-report-v2.spec.json'
    ).read_text())
    assert spec['dataset_id'] == 'openalex-denseon'
    assert spec['training_rows'] == 2_000_000
    assert len(_validate_score_grid(spec['training_rows'], spec['scores'], {'N2', 'U2-d', 'U2-n60'})) == 9


def test_staged_openalex_request_rejects_wrong_size_or_panel():
    import json
    from pathlib import Path
    spec = json.loads(Path(
        '/data2/latent-basemap-research/benchmark-20261019/reports/test-reports/'
        'openalex-denseon-2m-pooled-v1/openalex-denseon-2m-test-report-v2.spec.json'
    ).read_text())
    with pytest.raises(ValueError, match='unregistered test report training size'):
        _expected_panels(4_000_000)
    entries = [dict(x) for x in spec['scores']]
    entries[0]['reference_panel'] = 'train_union_proj_3x'
    with pytest.raises(ValueError, match='exactly the registered'):
        _validate_score_grid(2_000_000, entries, {'N2', 'U2-d', 'U2-n60'})
