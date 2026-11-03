"""Score corrected fits against the exact previously accepted public truth."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from .bootstrap import ROOT, OLD, REPO, sha, write
from experiments.benchmark_20261019.metrics import _registered_reference_roles
from experiments.benchmark_20261019.score_job_specs import prepare_reference_panel, set_source_selectors


def stage(key):
    outer_spec = json.loads((ROOT / 'specs' / f'{key}.json').read_text())
    research = 'parent_spec' in outer_spec
    fit_path = ROOT / ('research' if research else 'correction') / key / 'fit_receipt.json'
    review_path = ROOT / 'reports' / f'{key}-review.json'
    fit, review = (json.loads(p.read_text()) for p in (fit_path, review_path))
    assert fit['status'] == 'complete' and review['status'] == 'passed'
    assert review['fit_receipt']['sha256'] == sha(fit_path)
    binding = fit['binding']
    method = f"N{binding['dimension']}"
    manifest = Path(binding['role_manifest_path'])
    inputs = ROOT / 'score-inputs' / key
    inputs.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(outer_spec['parent_spec']).read_text()) if research else outer_spec
    dataset = outer_spec['dataset'] if research else 'openalex-denseon'
    coords = {role['manifest_role']: fit['inference_roles'][name]['coordinates']['path']
              for name, role in spec['roles'].items()}
    queries = {}
    for role in ('dev_queries', 'fitted_train_prefix4096'):
        source = 'train' if role.startswith('fitted') else 'dev_queries'
        qp, ip = inputs / f'{role}.coordinates.npy', inputs / f'{role}.ids.npy'
        assert not qp.exists() and not ip.exists(), 'score inputs are write-once'
        np.save(qp, np.load(fit['inference_roles'][source]['coordinates']['path'], mmap_mode='r')[:4096])
        np.save(ip, np.asarray(np.load(spec['roles'][source]['ids'], mmap_mode='r')[:4096], dtype=np.int64))
        queries[role] = (qp, ip)
    inventory_path = OLD / 'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory = json.loads(inventory_path.read_text())
    # Filter before opening any summary or numeric array: never read sealed test.
    panels = [p for p in inventory['panels'] if p['panel_kind'] == 'public'
              and p['dataset'] == dataset and p['method'] == method
              and p['training_rows'] == binding['train_rows']]
    assert len(panels) == 6, f'expected six public panels, got {len(panels)}'
    references, jobs, reference_counts = {}, [], {}
    for p in panels:
        old_path = Path(p['summary']['path'])
        assert sha(old_path) == p['summary']['sha256']
        old = json.loads(old_path.read_text())
        ci = old['comparison_identity']
        role, panel = ci['query_role'], ci['reference_panel']
        assert role in queries
        reference_roles = _registered_reference_roles(panel)
        assert reference_roles
        if panel not in references:
            references[panel] = prepare_reference_panel(manifest, {r: coords[r] for r in reference_roles},
                                                       panel=panel, output_dir=inputs / panel)
        ref = references[panel]['outputs']
        qp, ip = queries[role]
        out = ROOT / 'scores' / key / role / panel
        cfg = dict(old['identity']['config']['user'])
        # Some early panels retained a second name for the fit-review digest.
        # Keep that alias consistent when replacing their model coordinates.
        if 'manager_fit_review_sha256' in cfg:
            cfg['manager_fit_review_sha256'] = sha(review_path)
        cfg.update(coordinate_sha256={'query': sha(qp), 'reference': ref['coordinates']['sha256']},
                   fit_receipt=str(fit_path), fit_receipt_sha256=sha(fit_path),
                   fit_complete_receipt=str(fit_path.parent / 'complete.json'),
                   fit_complete_receipt_sha256=sha(fit_path.parent / 'complete.json'),
                   fit_review_receipt=str(review_path), fit_review_sha256=sha(review_path),
                   role_manifest_sha256=sha(manifest),
                   parent_public_summary=p['summary'])
        if research:
            cfg.update(method=outer_spec['arm'], research_run=key,
                       research_registration_sha256=outer_spec['registration_sha256'])
        else:
            cfg['common_recipe_correction'] = key
        argv = [str(REPO / '.venv/bin/python'), '-m', 'experiments.benchmark_20261019.metrics',
                '--query-map', str(qp), '--query-ids', str(ip),
                '--reference-map', ref['coordinates']['path'], '--reference-ids', ref['ids']['path'],
                '--truth-dir', old['truth_dir'], '--out', str(out),
                '--query-identity', old['query_artifact_identity'],
                '--reference-identity', old['reference_artifact_identity'],
                '--code-id', 'common-recipe-correction-20261021-v1', '--config', json.dumps(cfg),
                '--map-device', 'tree', '--role-manifest', str(manifest), '--source-metric', 'cosine']
        argv = set_source_selectors(argv, panel=panel, query_role=role,
                                    query_prefix_rows=4096 if role.startswith('fitted') else None)
        job = dict(id=f'{key}-{role}-{panel}-score-v1', argv=argv,
                   threads=2, memory_gib=4, seconds=7200, gpu=False, disk_gib=.1,
                   is_fit=False, expected_outputs=[str(out / 'summary.json')])
        path = ROOT / 'specs' / f"{job['id']}.job.json"
        assert not path.exists()
        write(path, job)
        jobs.append(str(path))
        reference_counts[str(path)] = ci['reference_count']
    # Exact scoring is approximately linear in reference population here.
    # Start both large union panels early rather than leaving one until last.
    # Numerical jobs, worker bounds and panel contents are unchanged.
    jobs.sort(key=lambda path: -reference_counts[path])
    write(ROOT / 'reports' / f'{key}-score-plan.json',
          dict(fit_review_sha256=sha(review_path), inventory_sha256=sha(inventory_path),
               public_panels=6, sealed_test_opened=False, jobs=jobs))
    return jobs


def run_job(path):
    for attempt in range(120):
        result = subprocess.run([str(REPO / '.venv/bin/python'), '-m',
                                 'experiments.ranking_zoom_20261021.scheduler', '--spec', path],
                                cwd=REPO, stdout=subprocess.DEVNULL)
        if result.returncode != 75:
            return {'job': path, 'returncode': result.returncode}
        time.sleep(20)
    return {'job': path, 'returncode': 75}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('key')
    a = p.parse_args()
    jobs = stage(a.key)
    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(run_job, jobs))
    write(ROOT / 'reports' / f'{a.key}-score-execution.json',
          dict(status='complete' if all(x['returncode'] == 0 for x in outcomes) else 'failed',
               outcomes=outcomes, sealed_test_opened=False))
    assert all(x['returncode'] == 0 for x in outcomes), outcomes
    review_path = ROOT / 'reports/score-reviews' / a.key / 'review.json'
    review_job = dict(id=f'{a.key}-score-review-v1', threads=2, memory_gib=4,
                      seconds=1800, gpu=False, disk_gib=.02,
                      argv=[str(REPO / '.venv/bin/python'), '-m',
                            'experiments.ranking_zoom_20261021.review_scores', a.key],
                      expected_outputs=[str(review_path)])
    jp = ROOT / 'specs' / f'{a.key}-score-review-v1.job.json'
    write(jp, review_job)
    outcome = run_job(str(jp))
    assert outcome['returncode'] == 0, outcome
    outer_spec = json.loads((ROOT / 'specs' / f'{a.key}.json').read_text())
    if 'parent_spec' not in outer_spec:
        # The correction is a baseline replacement, so retain the complete
        # registered development geometry and an explicit historical comparison.
        from .correction_diagnostics import execute, run as diagnose
        output = ROOT / 'reports' / f'{a.key}-historical-comparison.json'
        execute(a.key, 'historical-compare',
                'experiments.ranking_zoom_20261021.compare_correction', [a.key], [output], memory=2)
        diagnose(a.key)
        if outer_spec['roles']['train']['rows'] == 2000000 and outer_spec['dimension'] == 2:
            execute(a.key, 'common-baseline-snapshot',
                    'experiments.ranking_zoom_20261021.baseline_snapshot', [a.key],
                    [ROOT/'reports/common-2m-development-baseline-v1.json'], memory=2)
        if outer_spec['dimension'] == 3 or outer_spec['roles']['train']['rows'] == 4000000:
            baseline = 'oa-2000000-N2-common-v3'
            kind = 'dimension' if outer_spec['dimension'] == 3 else 'growth'
            execute(a.key, 'common-dimension-growth-comparison',
                    'experiments.ranking_zoom_20261021.compare_common_baselines', [a.key, baseline, kind],
                    [ROOT/'reports'/f'{a.key}-versus-{baseline}.json'], memory=2)


if __name__ == '__main__':
    main()
