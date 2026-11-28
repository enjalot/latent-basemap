"""Carry forward one unchanged fit admission and redistribute idle CPU grants."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json

from experiments.benchmark_20261019.manager_checkpoint_0808_v1 import (
    ROOT, bind, bound, read, sha,
)


def write_new(path, record):
    with path.open('x') as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print(json.dumps(bind(path)))


def main():
    phase = ROOT / 'phases/20261020-2m-completion-v1'
    previous = phase / 'resource-plan-v2.json'
    assert sha(previous) == 'c152d1f21e9235982868397911f8d7e92e6059065a467fe7e400c4c2d7e6891b'
    plan = deepcopy(read(previous))
    plan['allocations']['baseline_runner']['cpu_threads'] = 16
    plan['allocations']['metrics']['cpu_threads'] = 4
    assert sum(v['cpu_threads'] for v in plan['allocations'].values()) == 24
    assert sum(v['memory_gib'] for v in plan['allocations'].values()) == 88
    plan.update(
        created_utc=datetime.now(timezone.utc).isoformat(),
        supersedes=bind(previous),
        reason=(
            'Metrics currently uses one 4 CPU/12 GiB insertion lane. Reassign its '
            'four idle CPU threads to baseline, retaining all memory grants. Once '
            'Full DINO rate-60 fit releases 40 GiB, baseline may overlap Jina N2 '
            '(4 CPU/20 GiB), MiniLM rate-60 insertion (4 CPU/12 GiB), Jina '
            'rate-60 fit (4 CPU/24 GiB), and CLIP rate-60 insertion (4 CPU/12 GiB): '
            '16 CPU/68 GiB. Each launch still requires its unchanged numerical '
            'admission and the scheduler reserve checks.'
        ),
        manager_source=bind(__file__),
    )

    prior_admission = ROOT / 'reports/jina-multilingual-2m-ready-umap-manager-admission-v1.json'
    admission = read(prior_admission)
    assert admission['status'] == 'admitted' and not admission['failures']
    cell = next(c for c in admission['cells'] if c['method'] == 'U2-n60')
    assert cell['dataset'] == 'jina-multilingual' and cell['training_rows'] == 2_000_000
    checked = []
    for key in ('fit_spec', 'scheduler_spec', 'gather', 'gather_execution',
                'graph', 'graph_execution', 'manifest', 'role_audit'):
        bound(cell[key])
        checked.append(cell[key])
    runtime = cell['runtime_qualification']
    for key in ('contract', 'build_review', 'original_fit_spec'):
        bound(runtime[key])
        checked.append(runtime[key])
    assert bind(runtime['wrapper']['path']) == runtime['wrapper']
    checked.append(runtime['wrapper'])
    contract = bound(runtime['contract'])
    for path, digest in contract['code_dependencies'].items():
        assert sha(path) == digest
        checked.append({'path': path, 'sha256': digest})
    for path_key, hash_key in (
        ('base_python', 'base_python_binary_sha256'),
        ('umap_run_path', 'umap_run_sha256'),
        ('build_receipt_path', 'build_receipt_sha256'),
    ):
        assert sha(contract[path_key]) == contract[hash_key]
        checked.append({'path': contract[path_key], 'sha256': contract[hash_key]})
    assert Path(contract['overlay_path']).is_dir()
    assert Path(contract['mkl_library_directory']).is_dir()
    spec = bound(cell['scheduler_spec'])
    assert spec['threads'] == 4 and spec['memory_gib'] == 24 and spec['seconds'] == 6000
    assert not spec['gpu'] and spec['is_fit']
    assert not (ROOT / 'jobs' / spec['id'] / 'receipt.json').exists()
    assert not any(Path(p).exists() for p in spec['expected_outputs'])
    assert read(ROOT / 'campaign.json')['state'] == '2m_2d_completion'

    new_plan = phase / 'resource-plan-v3.json'
    write_new(new_plan, plan)
    write_new(ROOT / 'reports/jina-multilingual-2m-U2-n60-continuation-admission-v1.json', {
        'schema': 'manager-unchanged-fit-continuation-admission-v1',
        'status': 'admitted', 'failures': [], 'issued_by': '/root',
        'issued_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': cell['dataset'], 'method': cell['method'], 'training_rows': 2_000_000,
        'prior_numerical_admission': bind(prior_admission),
        'scheduler_spec': cell['scheduler_spec'], 'fit_spec': cell['fit_spec'],
        'resource_plan': bind(new_plan), 'checked_unchanged_bindings': checked,
        'source_arrays_or_test_values_read': False,
        'reason': 'Resume the already admitted, unchanged 2M fit after the campaign was reopened. Runtime preflight remains mandatory in the existing wrapper.',
        'manager_source': bind(__file__),
    })


if __name__ == '__main__':
    main()
