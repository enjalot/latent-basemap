from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.review_ready_neural_n3_v3 import bind, read, review_cell

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
N2_ADMISSION = ROOT / 'reports/dino-full2m-N2-manager-admission-v1.json'
N3_TEMPLATE = ROOT / 'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/specs/N3.json'
JINA_N2_ADMISSION = ROOT / 'reports/jina-clip-mini2m-neural-manager-admission-v2.json'
JINA_N3_TEMPLATE = ROOT / 'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/specs/N3.json'
FREEZE = ROOT / 'registrations/evaluation-freeze-v1.json'


def _write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    return path


def _fixture(tmp_path: Path, *, dataset='monet-dino-full'):
    if dataset == 'monet-dino-full':
        admission_path, template_path = N2_ADMISSION, N3_TEMPLATE
    elif dataset == 'jina-multilingual':
        admission_path, template_path = JINA_N2_ADMISSION, JINA_N3_TEMPLATE
    else:
        raise AssertionError(f'unconfigured fixture dataset: {dataset}')
    admission = read(admission_path)
    n2_cell = next(item for item in admission['cells'] if item['dataset'] == dataset)
    n2_cfg = read(Path(n2_cell['fit_spec']['path']))
    n2_job = read(Path(n2_cell['scheduler_spec']['path']))
    template = read(template_path)
    cfg = dict(template)
    cfg['edges_path'] = n2_cfg['edges_path']
    cfg['edges_receipt_path'] = n2_cfg['edges_receipt_path']
    cfg['expected_horizon_updates'] = n2_cell['full_successful_updates']
    cfg['upstream_artifacts'] = n2_cfg['upstream_artifacts']
    cfg['output_dir'] = str((tmp_path / 'fresh-n3-output').resolve())
    cfg_path = _write(tmp_path / 'N3.ready.json', cfg)
    job = dict(n2_job)
    job['id'] = 'manager-n3-ready-adapter-test'
    job['argv'] = [n2_job['argv'][0], n2_job['argv'][1], str(cfg_path.resolve())]
    job['expected_outputs'] = [str(Path(cfg['output_dir']) / 'fit_receipt.json')]
    job_path = _write(tmp_path / 'N3.ready.job.json', job)
    cell = {'dataset': dataset, 'n2_ready_admission': bind(admission_path),
            'n3_template': bind(template_path), 'n3_scheduler_spec': bind(job_path)}
    return cell, cfg, job


def _freeze():
    return read(FREEZE)


def test_positive_derives_n3_only_from_accepted_n2_and_frozen_template(tmp_path):
    cell, _, _ = _fixture(tmp_path)
    result = review_cell(ROOT, cell, _freeze())
    assert result['method'] == 'N3'
    assert result['training_rows'] == 2_000_000
    assert result['full_successful_updates'] == 338_938
    assert result['source_vector_values_loaded'] is False
    assert result['fit_executed'] is False


def test_positive_uses_actual_jina_n2_admission_and_matching_frozen_template(tmp_path):
    cell, _, _ = _fixture(tmp_path, dataset='jina-multilingual')
    result = review_cell(ROOT, cell, _freeze())
    assert result['dataset'] == 'jina-multilingual'
    assert result['full_successful_updates'] == 308_518
    assert result['fit_executed'] is False


@pytest.mark.parametrize('change, message', [
    ('dimension', 'frozen 3D 2M template'),
    ('graph', 'accepted N2 recipe'),
    ('seed', 'accepted N2 recipe'),
    ('horizon', 'accepted N2 recipe'),
    ('budget', 'budget exceeds accepted N2'),
    ('wrong_template', 'frozen 3D 2M template'),
    ('existing_output', 'fresh and absent'),
])
def test_changed_recipe_graph_horizon_template_budget_or_output_is_rejected(tmp_path, change, message):
    cell, cfg, job = _fixture(tmp_path)
    cfg_path = Path(job['argv'][2])
    if change == 'dimension':
        cfg['dimension'] = 2
    elif change == 'graph':
        cfg['edges_path'] = '/tmp/other-graph.npz'
    elif change == 'seed':
        cfg['seed'] = 43
    elif change == 'horizon':
        cfg['expected_horizon_updates'] += 1
    elif change == 'budget':
        job['seconds'] += 1
    elif change == 'wrong_template':
        wrong = dict(read(N3_TEMPLATE)); wrong['dimension'] = 2
        wrong_template = _write(tmp_path / 'wrong-template.json', wrong)
        cell['n3_template'] = bind(wrong_template)
    elif change == 'existing_output':
        Path(cfg['output_dir']).mkdir()
    _write(cfg_path, cfg)
    job_path = Path(cell['n3_scheduler_spec']['path'])
    _write(job_path, job)
    cell['n3_scheduler_spec'] = bind(job_path)
    with pytest.raises(ValueError, match=message):
        review_cell(ROOT, cell, _freeze())


def test_n2_admission_digest_must_be_current(tmp_path):
    cell, _, _ = _fixture(tmp_path)
    cell['n2_ready_admission']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='accepted N2 ready admission'):
        review_cell(ROOT, cell, _freeze())


def test_n3_scheduler_must_retain_n2_execution_recipe(tmp_path):
    cell, _, job = _fixture(tmp_path)
    job['cwd'] = '/tmp/alternate-working-directory'
    job_path = Path(cell['n3_scheduler_spec']['path'])
    _write(job_path, job)
    cell['n3_scheduler_spec'] = bind(job_path)
    with pytest.raises(ValueError, match='accepted N2 execution recipe'):
        review_cell(ROOT, cell, _freeze())


def test_mutated_upstream_receipt_is_rejected_by_live_digest_check(tmp_path):
    cell, n3_cfg, n3_job = _fixture(tmp_path)
    admission = read(N2_ADMISSION)
    n2_cell = admission['cells'][0]
    n2_cfg = read(Path(n2_cell['fit_spec']['path']))
    original_fuzzy = Path(n2_cell['upstream_artifacts']['fuzzy']['path'])
    changed_fuzzy = tmp_path / 'changed-fuzzy-receipt.json'
    changed_fuzzy.write_bytes(original_fuzzy.read_bytes() + b' ')

    # Keep admission, accepted N2 config, and candidate N3 config structurally
    # aligned, but retain the old fuzzy SHA to exercise the live receipt check.
    n2_cell['upstream_artifacts']['fuzzy']['path'] = str(changed_fuzzy)
    n2_cfg['upstream_artifacts']['fuzzy_receipt']['path'] = str(changed_fuzzy)
    n2_cfg['edges_receipt_path'] = str(changed_fuzzy)
    n2_cfg_path = _write(tmp_path / 'mutated-N2-config.json', n2_cfg)
    n2_cell['fit_spec'] = bind(n2_cfg_path)
    admission_path = _write(tmp_path / 'mutated-N2-admission.json', admission)
    cell['n2_ready_admission'] = bind(admission_path)

    n3_cfg['upstream_artifacts']['fuzzy_receipt']['path'] = str(changed_fuzzy)
    n3_cfg['edges_receipt_path'] = str(changed_fuzzy)
    n3_cfg_path = Path(n3_job['argv'][2])
    _write(n3_cfg_path, n3_cfg)
    n3_job_path = Path(cell['n3_scheduler_spec']['path'])
    _write(n3_job_path, n3_job)
    cell['n3_scheduler_spec'] = bind(n3_job_path)

    with pytest.raises(ValueError, match='accepted N2 fuzzy receipt binding is missing or changed'):
        review_cell(ROOT, cell, _freeze())


def test_job_must_not_have_existing_receipt(tmp_path):
    cell, _, job = _fixture(tmp_path)
    (ROOT / 'jobs' / job['id']).mkdir(parents=True)
    try:
        with pytest.raises(ValueError, match='job directory or receipt already exists'):
            review_cell(ROOT, cell, _freeze())
    finally:
        (ROOT / 'jobs' / job['id']).rmdir()
