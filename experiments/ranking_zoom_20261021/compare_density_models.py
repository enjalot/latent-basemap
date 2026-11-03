"""Compare corrected dimension/support models at identical deployment densities."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

from .bootstrap import ROOT, OLD, REPO, sha, write
from . import common_density as base
from .common_density import bind, COUNTS, calculate, metrics, audit, bootstrap
from .compare_ranking import bound_array, effect
from .correction_scores import run_job

MODELS = {'oa-2000000-N2-common-v3': (2000000, 2),
          'oa-2000000-N3-common-v3': (2000000, 3),
          'oa-4000000-N2-common-v3': (4000000, 2)}
TARGETS = tuple(k for k in MODELS if k != base.KEY)
REGISTRATION = ROOT/'reports/dimension-growth-density-registration-v1.json'
QUALIFICATION = ROOT/'reports/dimension-growth-density-qualification-v1.json'


def folder(key, count):
    return ROOT/'density-models'/key/str(count)


def load_inputs(key, count):
    assert key in MODELS and count in COUNTS
    _, _, qi, ri, truth, ci, paths, truth_files = base.load_inputs(count)
    fp = ROOT/'correction'/key/'fit_receipt.json'
    rp = ROOT/'reports'/f'{key}-review.json'
    fit, review = [json.loads(p.read_text()) for p in (fp, rp)]
    assert fit['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
    assert review['fit_receipt'] == bind(fp)
    parent = json.loads((ROOT/'correction'/base.KEY/'fit_receipt.json').read_text())
    b, p = fit['binding'], parent['binding']
    n, dim = MODELS[key]
    assert (b['train_rows'], b['dimension']) == (n, dim)
    for field in ('role_manifest_sha256', 'core_source_sha256', 'runner_source_sha256',
                  'umap_vendor_site_sha256', 'input_dim'):
        assert b[field] == p[field], field
    for field in ('recipe_id', 'seed', 'horizon_law', 'dose_multiplier'):
        assert b['recipe'][field] == p['recipe'][field], field
    changes = {'n_components'} if n == 2000000 else {'rankneg_window', 'total_steps_estimate', 'n_epochs'}
    assert {k: v for k, v in b['constructor'].items() if k not in changes} == {
        k: v for k, v in p['constructor'].items() if k not in changes}
    assert fit['realized_positive_lr_updates'] == fit['target_updates']
    if n == 2000000:
        assert b['train_ids_sha256'] == p['train_ids_sha256'] and b['edges_sha256'] == p['edges_sha256']
        assert fit['target_updates'] == parent['target_updates']
    manifest_path = Path(b['role_manifest_path'])
    assert sha(manifest_path) == b['role_manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    coords = {}
    for alias, role, expected_ids, expected_rows in (
            ('dev_queries', 'dev_queries', qi, 4096),
            ('projection', 'proj_4m' if n == 2000000 else 'proj_8m', ri, 2*n)):
        rec = fit['inference_roles'][alias]
        ip = Path(manifest['role_id_arrays'][role])
        ip = ip if ip.is_absolute() else manifest_path.parent/ip
        assert Path(rec['ids_path']) == ip
        assert sha(ip) == rec['ids_sha256'] == manifest['role_id_sha256'][role]
        cp = Path(rec['coordinates']['path'])
        assert sha(cp) == rec['coordinates']['sha256']
        ids, z = [np.load(x, mmap_mode='r', allow_pickle=False) for x in (ip, cp)]
        assert ids.shape == (expected_rows,) and z.shape == (expected_rows, dim) and z.dtype == np.float32
        assert np.isfinite(z).all()
        np.testing.assert_array_equal(ids[:len(expected_ids)], expected_ids)
        coords[alias] = z[:len(expected_ids)]
        paths += [ip, cp]
    paths += [fp, rp]
    ci = {**ci, 'method': f'N{dim}', 'training_rows': n, 'map_dimensions': dim,
          'fit_receipt_sha256': sha(fp), 'coordinate_parent_projection_role': 'proj_4m' if n == 2000000 else 'proj_8m'}
    return coords['dev_queries'], coords['projection'], qi, ri, truth, ci, list(dict.fromkeys(paths)), truth_files


def scalar_witnesses(q, refs, qi, ri, arrays, sample):
    count = len(refs)
    order = np.argsort(ri, kind='stable'); ordered = ri[order]
    for row in sample:
        distance = np.zeros(count, dtype=np.float64)
        for col in range(q.shape[1]):
            delta = np.asarray(refs[:, col], np.float64)-np.float64(q[row, col])
            distance += delta*delta
        lo, hi = arrays['truth_offsets'][row:row+2]
        tids = arrays['truth_ids'][lo:hi]; positions = order[np.searchsorted(ordered, tids)]
        np.testing.assert_array_equal(ri[positions], tids)
        for offset, pos in enumerate(positions):
            assert (distance < distance[pos]).sum() == arrays['rank_strictly_closer'][lo+offset]
            assert (distance == distance[pos]).sum() == arrays['rank_tie_count'][lo+offset]
        eligible = np.flatnonzero(distance <= np.partition(distance, 14)[14])
        top = eligible[np.lexsort((ri[eligible], distance[eligible]))][:15]
        np.testing.assert_array_equal(ri[top], arrays['map_top15_reference_ids'][row])
        np.testing.assert_array_equal(distance[top], arrays['map_top15_distance_squared'][row])


def score(key, count):
    started = time.monotonic(); out = folder(key, count); assert not out.exists()
    q, refs, qi, ri, truth, ci, paths, truth_files = load_inputs(key, count)
    result = calculate(q, refs, qi, ri, truth, ci)
    out.mkdir(parents=True)
    arrays = {}
    for name, value in result.items():
        if isinstance(value, np.ndarray):
            np.save(out/f'{name}.npy', value, allow_pickle=False); arrays[name] = f'{name}.npy'
    write(out/'summary.json', dict(schema='dimension-growth-development-density-score-v1', status='complete',
          comparison_identity=ci, budgets=list(metrics.PRIMARY_BUDGETS), arrays=arrays,
          array_sha256={name: sha(out/file) for name, file in arrays.items()},
          identity=dict(input_sha256={str(p): sha(p) for p in paths}, truth_artifact_sha256=truth_files),
          score=metrics._summary(result), elapsed_seconds=time.monotonic()-started,
          sealed_test_opened=False, source_vectors_read=False,
          scope='Same registered unseen projection prefixes and global eligibility C=1; source-distance excess is not evaluated.'))


def job_id(key, command, count=None):
    return f'{key}-density-model-{count}-{command}-v1' if count else f'{key}-density-model-{command}-v1'


def review(key, count):
    out = folder(key, count); sp = out/'summary.json'; summary = json.loads(sp.read_text())
    assert not (out/'review.json').exists()
    jp = ROOT/'jobs'/job_id(key, 'score', count)/'receipt.json'; job = json.loads(jp.read_text())
    assert job['status'] == 'complete' and job['returncode'] == 0
    sources = [json.loads(Path(job[f'source_snapshot_{w}']['path']).read_text())['files'] for w in ('before', 'after')]
    for name in ('experiments/ranking_zoom_20261021/compare_density_models.py',
                 'experiments/ranking_zoom_20261021/common_density.py',
                 'experiments/benchmark_20261019/metrics.py', 'experiments/benchmark_20261019/map_rank_tree.py'):
        assert sources[0][name] == sources[1][name] == sha(REPO/name)
    q, refs, qi, ri, truth, ci, paths, truth_files = load_inputs(key, count)
    assert summary['comparison_identity'] == ci
    assert summary['identity'] == dict(input_sha256={str(p): sha(p) for p in paths}, truth_artifact_sha256=truth_files)
    arrays = {}
    for name, file in summary['arrays'].items():
        assert sha(out/file) == summary['array_sha256'][name]
        arrays[name] = np.load(out/file, allow_pickle=False)
    for name in ('offsets', 'ids', 'weights'):
        np.testing.assert_array_equal(arrays['truth_'+name], truth[name])
    np.testing.assert_array_equal(arrays['eligible_reference_count'], np.full(4096, count))
    np.testing.assert_array_equal(arrays['coverage'], np.ones(4096))
    with contextlib.redirect_stdout(io.StringIO()):
        audit(sp, out/'arithmetic-review.json')
    sample = np.sort(np.random.default_rng(20261021).choice(len(q), 8, replace=False))
    scalar_witnesses(q, refs, qi, ri, arrays, sample)
    write(out/'review.json', dict(status='passed', summary=bind(sp), job_receipt=bind(jp),
          arithmetic=bind(out/'arithmetic-review.json'), query_rows=sample.tolist(),
          all_reference_rows_scanned=count, dimensions=q.shape[1],
          every_coordinate_and_id_bound_to_reviewed_fit=True,
          every_truth_array_bound_to_accepted_source_review=True, all_saved_array_hashes_checked=True,
          sealed_test_opened=False))


def report(key):
    registry = ROOT/'reports/research-cohort-registry-v1.json'
    cohort = next(c for c in json.loads(registry.read_text()) if c['dataset'] == 'openalex-denseon')
    groups = bound_array(cohort['query_roles']['dev_queries']['groups'])
    rows = []
    for count in COUNTS:
        inputs, arrays = [], []
        for root in (folder(key, count), base.BASE/str(count)):
            rp, sp = root/'review.json', root/'summary.json'
            r, s = [json.loads(p.read_text()) for p in (rp, sp)]
            assert r['status'] == 'passed' and r['summary'] == bind(sp)
            a = {}
            for name, file in s['arrays'].items():
                assert sha(root/file) == s['array_sha256'][name]
                a[name] = np.load(root/file, allow_pickle=False)
            inputs.append((s, bind(rp))); arrays.append(a)
        sa, sb = [s for s, _ in inputs]; aa, ab = arrays
        for field in ('query_ids_sha256', 'reference_ids_set_sha256', 'truth_identity_sha256', 'reference_count'):
            assert sa['comparison_identity'][field] == sb['comparison_identity'][field]
        assert sa['comparison_identity']['manifest_sha256'] == cohort['role_manifest']['sha256']
        np.testing.assert_array_equal(aa['budget_labels'], ab['budget_labels'])
        np.testing.assert_array_equal(aa['actual_budget'], ab['actual_budget'])
        budgets = aa['budget_labels'].tolist()
        rows.append(dict(reference_count=count, candidate_review=inputs[0][1], baseline_review=inputs[1][1],
            budgets={b: dict(**effect(aa['recall'][:, j], ab['recall'][:, j], groups),
                candidate_ci95=bootstrap(aa['recall'][:, j], groups).tolist(),
                actual_budget=float(aa['actual_budget'][:, j].mean()),
                candidate_zero_fraction=float((aa['recall'][:, j] == 0).mean()),
                baseline_zero_fraction=float((ab['recall'][:, j] == 0).mean())) for j, b in enumerate(budgets)},
            zero_B250_tail_difference_pp=effect((aa['recall'][:, budgets.index('B250')] == 0).astype(float),
                                               (ab['recall'][:, budgets.index('B250')] == 0).astype(float), groups)))
    out = ROOT/'reports'/f'{key}-density-versus-2m2d-v1.json'; assert not out.exists()
    write(out, dict(schema='dimension-growth-development-density-comparison-v1', status='passed',
        generated_utc=datetime.now(timezone.utc).isoformat(), candidate=key, baseline=base.KEY,
        registration=bind(REGISTRATION), qualification=bind(QUALIFICATION),
        candidate_fit=bind(ROOT/'correction'/key/'fit_receipt.json'),
        baseline_fit=bind(ROOT/'correction'/base.KEY/'fit_receipt.json'),
        panels=rows, bootstrap=dict(replicates=2000, seed=20261019, unit='family', intervals='conditional, pointwise'),
        interpretation=('Same training rows, graph and update budget, different map dimension.' if MODELS[key][0] == 2000000 else
                        'Training support and edge-scaled optimization dose both increase; this is not an isolated support-size effect.'),
        population='Identical development queries and 1M/2M/4M prefixes of unseen proj_4m for every model; distinct from the fixed-1M benchmark reference population.',
        global_eligibility=True, new_gpu_training=False, source_distance_excess_evaluated=False,
        sealed_test_opened=False))


def execute(key, command, count=None):
    ident = job_id(key, command, count)
    out = (folder(key, count)/('summary.json' if command == 'score' else 'review.json')) if count else ROOT/'reports'/f'{key}-density-versus-2m2d-v1.json'
    spec = dict(id=ident, threads=2, memory_gib=4, seconds=3600, gpu=False, disk_gib=.05,
                argv=[str(REPO/'.venv/bin/python'), '-m', 'experiments.ranking_zoom_20261021.compare_density_models',
                      command, key, *([str(count)] if count else [])], expected_outputs=[str(out)])
    path = ROOT/'specs'/f'{ident}.job.json'
    assert not path.exists() and not out.exists(); write(path, spec)
    assert run_job(str(path))['returncode'] == 0
    return ROOT/'jobs'/ident/'receipt.json'


def stage(key):
    assert key in TARGETS
    reg, qual = [json.loads(p.read_text()) for p in (REGISTRATION, QUALIFICATION)]
    assert reg['qualification'] == bind(QUALIFICATION)
    assert qual['status'] == 'passed' and qual['scorer'] == bind(Path(__file__))
    for count in COUNTS:
        load_inputs(key, count)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = list(pool.map(lambda n: execute(key, 'score', n), reversed(COUNTS)))
    jobs += [execute(key, 'review', n) for n in COUNTS]
    jobs.append(execute(key, 'report'))
    receipts = [json.loads(p.read_text()) for p in jobs]
    assert all(r['status'] == 'complete' for r in receipts)
    start = min(datetime.fromisoformat(r['started_utc']) for r in receipts)
    end = max(datetime.fromisoformat(r['ended_utc']) for r in receipts)
    write(ROOT/'reports'/f'{key}-density-model-cost-v1.json', dict(status='complete',
        jobs=[bind(p) for p in jobs], elapsed_seconds=(end-start).total_seconds(),
        cpu_worker_seconds=sum(r['cpu_seconds'] for r in receipts), gpu_job_seconds=0,
        scope='First score through final paired density report; existing model, projections and exact source truth are sunk inputs.'))


if __name__ == '__main__':
    command, key, *rest = sys.argv[1:]
    {'score': score, 'review': review, 'report': report, 'stage': stage}[command](key, *([int(rest[0])] if rest else []))
