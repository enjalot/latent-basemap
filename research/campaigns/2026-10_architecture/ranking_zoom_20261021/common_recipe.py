"""Dataset-independent baseline correction with exact input and recipe checks."""
from __future__ import annotations
import copy
import csv
import json
from pathlib import Path
from .bootstrap import ROOT, OLD, REPO, sha, write


def make_spec(old_spec, exemplar, output, edge_receipt):
    spec = copy.deepcopy(old_spec)
    for key in ('checkpoint_interval_updates', 'model_seed', 'sampler_seed',
                'updates', 'report_interval_updates', 'load_batch_size'):
        spec.pop(key, None)
    for key in ('checkpoint_every_epochs', 'gpu_resident_data', 'gpu_resident_vram_budget_gb',
                'memory_fraction', 'seed', 'torch_threads', 'umap_vendor_site',
                'umap_vendor_site_sha256', 'inference_batch_size'):
        spec[key] = copy.deepcopy(exemplar[key])
    spec['output_dir'] = str(output)
    spec['dataset'] = f"openalex-denseon-common-recipe-v2-{spec['roles']['train']['rows']}-N{spec['dimension']}"
    spec['edges_receipt_path'] = str(edge_receipt)
    edges = json.loads(edge_receipt.read_text())
    spec['edges_path'] = edges['edges']['path']
    from experiments.benchmark_20261019.parametric_fit import champion_config
    recipe = champion_config(spec['roles']['train']['rows'], edges['edge_count'], spec['dimension'], 768, seed=42)
    spec['expected_horizon_updates'] = recipe['horizon_updates']
    # Only a terminal checkpoint is needed for completed fresh baseline runs.
    # Training dose and update schedule are unaffected by checkpoint frequency.
    spec['checkpoint_every_epochs'] = recipe['n_epochs']
    spec['verbose'] = True
    return spec


def audit(spec):
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    from experiments.benchmark_20261019.parametric_fit import champion_config, directory_sha
    assert not {'updates', 'model_seed', 'sampler_seed', 'resume_from'} & spec.keys()
    assert spec['seed'] == 42
    role_audit = audit_spec_contract(spec)
    ep = Path(spec['edges_receipt_path'])
    edge = json.loads(ep.read_text())
    assert edge['status'] == 'complete'
    assert edge['source_manifest_id'] == spec['role_manifest_id']
    assert edge['rows'] == spec['roles']['train']['rows']
    for ek, rk in [('ordered_ids_sha256', 'role_id_manifest_sha256'), ('store_rows_sha256', 'role_store_rows_manifest_sha256')]:
        assert edge['role_identity'][ek] == role_audit[rk]['train']
    assert sha(spec['edges_path']) == edge['edges']['sha256']
    assert directory_sha(Path(spec['umap_vendor_site'])) == spec['umap_vendor_site_sha256']
    recipe = champion_config(edge['rows'], edge['edge_count'], spec['dimension'], 768, seed=42)
    assert recipe['horizon_updates'] == spec['expected_horizon_updates']
    baseline = json.loads((ROOT / 'reports/common-recipe-audit-v1.json').read_text())['non_openalex_shared_constructor']
    constructor = dict(recipe['kwargs'], gpu_resident_data=spec['gpu_resident_data'])
    common = {k: v for k, v in constructor.items() if k not in
              ('n_components', 'n_epochs', 'total_steps_estimate', 'rankneg_window', 'gpu_resident_vram_budget_gb')}
    assert common == baseline, (common, baseline)
    return dict(status='passed', common_constructor_matches_all_seven_conditions=True,
                native_overrides_absent=True, fresh_output=not Path(spec['output_dir']).exists(),
                role_audit=role_audit, resolved_recipe=recipe,
                edge_receipt_sha256=sha(ep), training_implementation_sha256=sha(REPO / 'experiments/benchmark_20261019/parametric_fit.py'),
                training_core_sha256=sha(REPO / 'basemap/pumap/parametric_umap/core.py'))


def main():
    rows = list(csv.DictReader((OLD / 'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv').open()))
    exemplar_cell = next(r for r in rows if r['dataset'] == 'jina-fineweb-en' and r['training_rows'] == '2000000' and r['method'] == 'N2')
    exemplar_job = json.loads(Path(exemplar_cell['fit_job_receipt_path']).with_name('spec.json').read_text())
    exemplar = json.loads(Path(exemplar_job['argv'][-1]).read_text())
    inventory = []
    for cell in rows:
        if cell['dataset'] != 'openalex-denseon' or cell['method'] not in ('N2', 'N3') or not cell['fit_receipt_path']:
            continue
        old_job = json.loads(Path(cell['fit_job_receipt_path']).with_name('spec.json').read_text())
        old_spec_path = Path(old_job['argv'][-1])
        old_spec = json.loads(old_spec_path.read_text())
        edge_receipt = Path(old_spec['graph']['directory']).parent / 'fuzzy/fuzzy_receipt.json'
        key = f"oa-{cell['training_rows']}-{cell['method']}-common-v2"
        if not edge_receipt.exists():
            inventory.append(dict(key=key, state='needs_fuzzy', graph_dir=old_spec['graph']['directory'], old_spec=str(old_spec_path)))
            continue
        spec = make_spec(old_spec, exemplar, ROOT / 'correction' / key, edge_receipt)
        sp = ROOT / 'specs' / f'{key}.json'
        write(sp, spec)
        result = audit(spec)
        result.update(spec_path=str(sp), spec_sha256=sha(sp), old_spec_path=str(old_spec_path), old_spec_sha256=sha(old_spec_path))
        write(ROOT / 'reports' / f'{key}-admission.json', result)
        seconds = 3600 if int(cell['training_rows']) < 1000000 else 9000 if int(cell['training_rows']) == 2000000 else 16000
        job = dict(id=key, argv=[str(REPO / '.venv/bin/python'), str(REPO / 'experiments/benchmark_20261019/parametric_fit.py'), str(sp)],
                   threads=4, memory_gib=20 if int(cell['training_rows']) <= 2000000 else 28,
                   seconds=seconds, gpu=True, disk_gib=2, is_fit=True,
                   expected_outputs=[str(Path(spec['output_dir']) / 'complete.json')])
        write(ROOT / 'specs' / f'{key}.job.json', job)
        inventory.append(dict(key=key, state='admitted', updates=spec['expected_horizon_updates'], job=str(ROOT / 'specs' / f'{key}.job.json')))
    write(ROOT / 'reports/correction-queue-v1.json', inventory)
    print(json.dumps(inventory, indent=2))


if __name__ == '__main__':
    main()
