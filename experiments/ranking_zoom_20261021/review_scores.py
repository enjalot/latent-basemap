"""Independent arithmetic plus exhaustive FP64 map-rank witnesses."""
from __future__ import annotations
import contextlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from .bootstrap import ROOT, sha, write
from experiments.benchmark_20261019.review_score import audit as arithmetic_audit
from experiments.benchmark_20261019.metrics import _registered_reference_roles


def coordinate_identity(summary_path, job_spec):
    """Independently compare every scored row to its reviewed fit and role IDs."""
    summary = json.loads(Path(summary_path).read_text())
    user = summary['identity']['config']['user']
    fit_path, review_path = Path(user['fit_receipt']), Path(user['fit_review_receipt'])
    assert sha(fit_path) == user['fit_receipt_sha256']
    assert sha(review_path) == user['fit_review_sha256']
    fit, review = json.loads(fit_path.read_text()), json.loads(review_path.read_text())
    assert fit['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
    assert review['fit_receipt'] == dict(path=str(fit_path), sha256=sha(fit_path))
    manifest_path = Path(fit['binding']['role_manifest_path'])
    assert sha(manifest_path) == fit['binding']['role_manifest_sha256'] == user['role_manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    assert manifest['manifest_id'] == user['role_manifest_id'] == fit['binding']['role_manifest_id']
    argv = job_spec['argv']
    def scored(flag):
        path = Path(argv[argv.index('--'+flag)+1])
        assert sha(path) == summary['identity']['input_sha256'][str(path)]
        return np.load(path, mmap_mode='r', allow_pickle=False)
    qi, ri, qmap, rmap = [scored(name) for name in ('query-ids', 'reference-ids', 'query-map', 'reference-map')]
    def role_ids(role):
        p = Path(manifest['role_id_arrays'][role])
        p = p if p.is_absolute() else manifest_path.parent/p
        assert sha(p) == manifest['role_id_sha256'][role]
        return np.load(p, mmap_mode='r', allow_pickle=False)
    def coordinates(role):
        item = fit['inference_roles'][role]
        rec = item['coordinates']
        assert sha(rec['path']) == rec['sha256']
        assert sha(item['ids_path']) == item['ids_sha256']
        value = np.load(rec['path'], mmap_mode='r', allow_pickle=False)
        assert value.dtype == np.float32 and value.shape[1] == fit['binding']['dimension']
        return value
    def bitwise(a, b):
        assert a.dtype == b.dtype == np.float32 and a.shape == b.shape
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    fitted = user['query_role'] == 'fitted_train_prefix4096'
    assert user['query_role'] in ('dev_queries', 'fitted_train_prefix4096')
    np.testing.assert_array_equal(qi, role_ids('train_512k' if fitted else 'dev_queries')[:4096])
    bitwise(qmap, coordinates('train' if fitted else 'dev_queries')[:4096])
    offset = 0
    refs = _registered_reference_roles(user['reference_panel'])
    assert refs
    for role in refs:
        ids = role_ids(role)
        fit_role = 'train' if role.startswith('train_') else 'projection' if role.startswith('proj_') else role
        assert fit['inference_roles'][fit_role]['ids_sha256'] == manifest['role_id_sha256'][role]
        np.testing.assert_array_equal(ri[offset:offset+len(ids)], ids)
        bitwise(rmap[offset:offset+len(ids)], coordinates(fit_role))
        offset += len(ids)
    assert offset == len(ri) == len(rmap) and len(qi) == len(qmap) == 4096
    return dict(status='passed', exact_registered_query_and_reference_order=True,
                all_coordinates_bitwise_equal_reviewed_fit=True, reference_rows=offset,
                fit_receipt=dict(path=str(fit_path), sha256=sha(fit_path)))


def witness(summary_path, job_spec):
    summary = json.loads(Path(summary_path).read_text())
    argv = job_spec['argv']
    arg = lambda flag: argv[argv.index(flag)+1]
    assert summary['comparison_identity']['query_role'] in ('dev_queries', 'fitted_train_prefix4096')
    q = np.load(arg('--query-map'), mmap_mode='r')
    refs = np.asarray(np.load(arg('--reference-map'), mmap_mode='r'), np.float64)
    qi, ri = (np.load(arg(f'--{name}-ids'), mmap_mode='r') for name in ('query', 'reference'))
    folder = Path(summary_path).parent
    arrays = {name: np.load(folder / summary['arrays'][name], mmap_mode='r') for name in
              ('truth_ids', 'truth_offsets', 'rank_strictly_closer', 'rank_tie_count',
               'map_top15_reference_ids', 'map_top15_distance_squared')}
    id_order = np.argsort(ri, kind='stable')
    ordered_ids = ri[id_order]
    sample = np.sort(np.random.default_rng(20261021).choice(len(q), size=8, replace=False))
    count = 0
    for row in sample:
        d = np.zeros(len(refs), dtype=np.float64)
        for col in range(refs.shape[1]):
            delta = refs[:, col] - np.float64(q[row, col])
            d += delta * delta
        d[ri == qi[row]] = np.inf
        lo, hi = arrays['truth_offsets'][row:row+2]
        truth_ids = arrays['truth_ids'][lo:hi]
        positions = id_order[np.searchsorted(ordered_ids, truth_ids)]
        np.testing.assert_array_equal(ri[positions], truth_ids)
        for offset, pos in enumerate(positions):
            assert np.isfinite(d[pos])
            strict, ties = int(np.sum(d < d[pos])), int(np.sum(d == d[pos]))
            assert strict == arrays['rank_strictly_closer'][lo+offset]
            assert ties == arrays['rank_tie_count'][lo+offset]
            count += 1
        cutoff = np.partition(d, 14)[14]
        eligible = np.flatnonzero(d <= cutoff)
        ordered = eligible[np.lexsort((ri[eligible], d[eligible]))][:15]
        np.testing.assert_array_equal(ri[ordered], arrays['map_top15_reference_ids'][row])
        np.testing.assert_array_equal(d[ordered], arrays['map_top15_distance_squared'][row])
    return dict(status='passed', query_rows=sample.tolist(), truth_rank_intervals=count,
                all_reference_rows_scanned=len(refs), exact_top15_and_distances=True,
                arithmetic='independent ordered FP64 subtraction-square-sum, exhaustive strict/tie counts; stable-ID top15 ties')


def run(key):
    plan_path = ROOT / 'reports' / f'{key}-score-plan.json'
    plan = json.loads(plan_path.read_text())
    panels = []
    out = ROOT / 'reports/score-reviews' / key
    assert not out.exists(), 'reviews are write-once'
    out.mkdir(parents=True)
    for i, spec_path in enumerate(plan['jobs']):
        spec = json.loads(Path(spec_path).read_text())
        job_path = ROOT / 'jobs' / spec['id'] / 'receipt.json'
        job = json.loads(job_path.read_text())
        assert job['status'] == 'complete' and job['returncode'] == 0
        snapshots = [json.loads(Path(job[f'source_snapshot_{when}']['path']).read_text())['files'] for when in ('before','after')]
        names = [f'experiments/benchmark_20261019/{n}.py' for n in ('metrics','map_rank_tree','source_store','schema')]
        assert all(snapshots[0][n] == snapshots[1][n] for n in names)
        summary = Path(spec['expected_outputs'][0])
        with contextlib.redirect_stdout(io.StringIO()):
            arithmetic = arithmetic_audit(summary, out / f'{i}-arithmetic.json')
        identity = coordinate_identity(summary, spec)
        w = witness(summary, spec)
        data = json.loads(summary.read_text())
        bindings = {name: dict(path=str(summary.parent/rel), sha256=sha(summary.parent/rel))
                    for name, rel in data['arrays'].items()}
        panels.append(dict(summary=dict(path=str(summary), sha256=sha(summary)),
                           job_receipt=dict(path=str(job_path),sha256=sha(job_path)),
                           arithmetic_review=dict(path=str(out/f'{i}-arithmetic.json'),sha256=sha(out/f'{i}-arithmetic.json')),
                           coordinate_identity=identity, map_witness=w, score_array_files=bindings))
    result = dict(schema='public-score-independent-review-v1',status='passed',failures=[],
                  score_plan_sha256=sha(plan_path),panels=panels,sealed_test_opened=False,
                  source_vectors_read=False,scope='Full saved arithmetic, every scored coordinate/ID bitwise bound to the reviewed model, and eight exhaustive coordinate-rank/top15 witnesses per panel; fixed prequalified source truth.')
    write(out / 'review.json', result)
    print(json.dumps({'key':key,'status':'passed','panels':len(panels)}))


if __name__ == '__main__':
    run(sys.argv[1])
