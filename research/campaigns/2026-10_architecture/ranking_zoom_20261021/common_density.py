"""Re-score the registered unseen-density ladder with corrected 2M coordinates.

Uses the unchanged exact map-rank and retrieval routines. No source search,
model training, sealed roles, or source-distance-excess claim is introduced.
"""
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
from .correction_scores import run_job
from .compare_ranking import bound_array
from experiments.benchmark_20261019 import metrics, map_rank_tree, density_curve_truth
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.review_score import audit
from experiments.benchmark_20261019.review_development_reports import bootstrap

KEY = 'oa-2000000-N2-common-v3'
COUNTS = (1000000, 2000000, 4000000)
BASE = ROOT/'density'/KEY
TRUTH_REVIEW = OLD/'reports/openalex2m-density-truth-manager-execution-review-v2.json'


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def load_inputs(count):
    assert count in COUNTS
    fp = ROOT/'correction'/KEY/'fit_receipt.json'
    rp = ROOT/'reports'/f'{KEY}-review.json'
    fit, review = [json.loads(p.read_text()) for p in (fp, rp)]
    assert fit['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
    assert review['fit_receipt'] == bind(fp)
    b = fit['binding']
    assert b['train_rows'] == 2000000 and b['dimension'] == 2
    assert b['recipe']['recipe_id'] == 'parametric-umap-image-map-champion-bs16k-v1'
    mp = Path(b['role_manifest_path'])
    assert sha(mp) == b['role_manifest_sha256']
    manifest = json.loads(mp.read_text())
    assert manifest['dataset_id'] == 'openalex-denseon'
    assert manifest['manifest_id'] == b['role_manifest_id']
    ap = Path(review['role_audit']['path'])
    assert bind(ap) == review['role_audit']
    accepted = json.loads(ap.read_text())
    assert accepted['status'] == 'passed' and not accepted['failures']
    assert accepted['manifest_sha256'] == sha(mp)
    paths = [fp, rp, mp, ap, TRUTH_REVIEW]
    data, selectors = {}, {}
    for role, alias, expected in [('dev_queries', 'dev_queries', 4096), ('proj_4m', 'projection', 4000000)]:
        ip, sp = [Path(manifest[field][role]) for field in ('role_id_arrays', 'role_arrays')]
        ip = ip if ip.is_absolute() else mp.parent/ip
        sp = sp if sp.is_absolute() else mp.parent/sp
        assert sha(ip) == manifest['role_id_sha256'][role]
        assert sha(sp) == manifest['role_array_sha256'][role]
        rec = fit['inference_roles'][alias]
        assert Path(rec['ids_path']) == ip and rec['ids_sha256'] == sha(ip)
        cp = Path(rec['coordinates']['path'])
        assert sha(cp) == rec['coordinates']['sha256']
        ids, coords, rows = [np.load(p, mmap_mode='r', allow_pickle=False) for p in (ip, cp, sp)]
        assert coords.dtype == np.float32 and coords.shape == (expected, 2)
        assert ids.shape == rows.shape == (expected,) and manifest['role_sizes'][role] == expected
        assert np.isfinite(coords).all()
        paths += [ip, sp, cp]
        data[role] = (ids, coords)
        selectors[role] = (rows, ip, sp)
    tr = json.loads(TRUTH_REVIEW.read_text())
    assert tr['status'] == 'passed' and not tr['failures']
    panel = f'proj_4m_prefix_{count}'
    record = next(p for p in tr['panels'] if p['panel'] == panel)
    tp = Path(record['truth_metadata']['path'])
    assert bind(tp) == record['truth_metadata']
    metadata, arrays = _load_truth_panel(tp.parent)
    assert metadata['query_role'] == 'dev_queries' and metadata['reference_panel'] == panel
    assert metadata['reference_count'] == count and metadata['manifest_file_sha256'] == sha(mp)
    assert metadata['manifest_id'] == manifest['manifest_id'] and metadata['dataset_id'] == 'openalex-denseon'
    assert metadata['truth_is_shared_across_methods']
    assert record['global_scalar_witnesses_passed'] and record['ordered_prefix_and_physical_traversal_verified']
    qi, q = data['dev_queries']; ri, refs = [a[:count] for a in data['proj_4m']]
    ah = density_curve_truth._hash_array
    assert metadata['query_order_sha256'] == ah(np.asarray(qi, np.int64))
    prefix = metadata['reference_prefix_selection']
    assert prefix['stable_ids_sha256'] == ah(np.asarray(ri))
    assert prefix['selector_sha256'] == ah(np.asarray(selectors['proj_4m'][0][:count]))
    assert prefix['parent_stable_ids_file_sha256'] == sha(selectors['proj_4m'][1])
    assert prefix['parent_selector_file_sha256'] == sha(selectors['proj_4m'][2])
    assert metadata['query_role_ids_sha256'] == sha(selectors['dev_queries'][1])
    assert metadata['query_role_rows_sha256'] == sha(selectors['dev_queries'][2])
    assert not np.isin(qi, ri).any() and len(np.unique(ri)) == count
    truth_files = {str(tp): sha(tp)}
    for name, digest in record['files_sha256'].items():
        assert sha(tp.parent/name) == digest == metadata['files_sha256'][name]
        truth_files[str(tp.parent/name)] = digest
    identity = dict(dataset_id='openalex-denseon', method='N2', training_rows=2000000,
                    query_role='dev_queries', reference_panel=panel, reference_role='proj_4m',
                    reference_count=count, map_dimensions=2,
                    query_ids_sha256=metrics.array_sha256(np.asarray(qi, np.int64)),
                    reference_ids_set_sha256=metrics.array_sha256(np.sort(np.asarray(ri, np.int64))),
                    truth_identity_sha256=metrics.truth_identity_sha256({**metadata, **arrays}),
                    manifest_sha256=sha(mp), fit_receipt_sha256=sha(fp))
    return q, refs, qi, ri, {**metadata, **arrays}, identity, paths, truth_files


def calculate(q, refs, qi, ri, truth, identity):
    ranks = map_rank_tree.exact_map_rank_tree(q, refs, qi, ri, truth, k=15,
                                             dense_candidate_fraction=.5, dense_chunk_rows=65536)
    return metrics.score_exact(q, refs, qi, ri, truth, budgets=metrics.PRIMARY_BUDGETS,
        scaled_fractions=metrics.SCALED_FRACTIONS, k=15, rank_result=ranks, comparison_identity=identity)


def score(count):
    start = time.monotonic()
    out = BASE/str(count)
    assert not out.exists()
    q, refs, qi, ri, truth, ci, paths, truth_files = load_inputs(count)
    result = calculate(q, refs, qi, ri, truth, ci)
    out.mkdir(parents=True)
    arrays = {}
    for name, value in result.items():
        if isinstance(value, np.ndarray):
            np.save(out/f'{name}.npy', value, allow_pickle=False)
            arrays[name] = f'{name}.npy'
    write(out/'summary.json', dict(schema='common-recipe-development-density-score-v1', status='complete',
        comparison_identity=ci, budgets=list(metrics.PRIMARY_BUDGETS), arrays=arrays,
        array_sha256={name: sha(out/file) for name, file in arrays.items()},
        identity=dict(input_sha256={str(p): sha(p) for p in paths}, truth_artifact_sha256=truth_files),
        score=metrics._summary(result), elapsed_seconds=time.monotonic()-start,
        sealed_test_opened=False, source_vectors_read=False,
        scope='Registered unseen projection prefixes; global eligibility C=1. Source-distance excess is not evaluated.'))


def review(count):
    out = BASE/str(count)
    assert not (out/'review.json').exists()
    sp = out/'summary.json'; summary = json.loads(sp.read_text())
    jp = ROOT/'jobs'/f'{KEY}-density-{count}-score-v1'/'receipt.json'
    job = json.loads(jp.read_text())
    assert job['status'] == 'complete' and job['returncode'] == 0
    sources = [json.loads(Path(job[f'source_snapshot_{w}']['path']).read_text())['files'] for w in ('before', 'after')]
    for name in ['experiments/ranking_zoom_20261021/common_density.py',
                 'experiments/benchmark_20261019/metrics.py', 'experiments/benchmark_20261019/map_rank_tree.py']:
        assert sources[0][name] == sources[1][name] == sha(REPO/name)
    q, refs, qi, ri, truth, ci, paths, truth_files = load_inputs(count)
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
        arithmetic = audit(sp, out/'arithmetic-review.json')
    order = np.argsort(ri, kind='stable'); ordered_ids = ri[order]
    sample = np.sort(np.random.default_rng(20261021).choice(len(q), 8, replace=False))
    for row in sample:
        distance = np.zeros(count, dtype=np.float64)
        for col in range(2):
            delta = np.asarray(refs[:, col], np.float64)-np.float64(q[row, col])
            distance += delta*delta
        lo, hi = arrays['truth_offsets'][row:row+2]
        tids = arrays['truth_ids'][lo:hi]; positions = order[np.searchsorted(ordered_ids, tids)]
        np.testing.assert_array_equal(ri[positions], tids)
        for offset, pos in enumerate(positions):
            assert (distance < distance[pos]).sum() == arrays['rank_strictly_closer'][lo+offset]
            assert (distance == distance[pos]).sum() == arrays['rank_tie_count'][lo+offset]
        eligible = np.flatnonzero(distance <= np.partition(distance, 14)[14])
        top = eligible[np.lexsort((ri[eligible], distance[eligible]))][:15]
        np.testing.assert_array_equal(ri[top], arrays['map_top15_reference_ids'][row])
        np.testing.assert_array_equal(distance[top], arrays['map_top15_distance_squared'][row])
    write(out/'review.json', dict(status='passed', summary=bind(sp), job_receipt=bind(jp),
        arithmetic=bind(out/'arithmetic-review.json'), query_rows=sample.tolist(),
        all_reference_rows_scanned=count, every_coordinate_and_id_bound_to_reviewed_fit=True,
        every_truth_array_bound_to_accepted_source_review=True, all_saved_array_hashes_checked=True,
        sealed_test_opened=False))


def report():
    output = ROOT/'reports'/f'{KEY}-density-curve-v1.json'
    assert not output.exists()
    registry = ROOT/'reports/research-cohort-registry-v1.json'
    cohort = next(c for c in json.loads(registry.read_text()) if c['dataset'] == 'openalex-denseon')
    groups = bound_array(cohort['query_roles']['dev_queries']['groups'])
    rows = []
    for count in COUNTS:
        folder = BASE/str(count)
        review = json.loads((folder/'review.json').read_text())
        assert review['status'] == 'passed' and bind(folder/'summary.json') == review['summary']
        s = json.loads((folder/'summary.json').read_text())
        arrays = {n: np.load(folder/f, allow_pickle=False) for n, f in s['arrays'].items()}
        assert s['comparison_identity']['manifest_sha256'] == cohort['role_manifest']['sha256']
        for name, file in s['arrays'].items():
            assert sha(folder/file) == s['array_sha256'][name]
        row = dict(reference_count=count, review=bind(folder/'review.json'), budgets={})
        for j, label in enumerate(arrays['budget_labels'].tolist()):
            values = arrays['recall'][:, j]
            row['budgets'][label] = dict(mean=float(values.mean()), ci95=bootstrap(values, groups).tolist(),
                actual_budget=float(arrays['actual_budget'][:, j].mean()),
                zero_fraction=float((values == 0).mean()))
        rows.append(row)
    write(output, dict(schema='common-recipe-fixed-2m-density-curve-v1', status='passed',
        generated_utc=datetime.now(timezone.utc).isoformat(), training_rows=2000000,
        query_role='dev_queries', query_count=4096, family_count=len(np.unique(groups)),
        frozen_model=bind(ROOT/'correction'/KEY/'fit_receipt.json'), panels=rows,
        registration=bind(ROOT/'reports/common-density-correction-registration-v1.json'),
        cohort_registry_sha256=sha(registry), bootstrap=dict(replicates=2000, seed=20261019, unit='family'),
        source_distance_excess_evaluated=False, sealed_test_opened=False,
        interpretation='Same corrected model and development queries; nested unseen projection prefixes with separate exact source truth. No additional fitting. This is not the separate fixed-1M heldout-reference population.'))


def stage():
    qualification_path = ROOT/'reports/common-density-qualification-v2.json'
    qualification = json.loads(qualification_path.read_text())
    assert qualification['status'] == 'passed' and qualification['scorer'] == bind(Path(__file__))
    registration = ROOT/'reports/common-density-correction-registration-v1.json'
    assert not registration.exists()
    write(registration, dict(status='registered', registered_utc=datetime.now(timezone.utc).isoformat(),
        model=bind(ROOT/'correction'/KEY/'fit_receipt.json'), prefix_counts=list(COUNTS),
        query_role='dev_queries', reference_role='proj_4m', global_eligibility=True,
        source_truth_review=bind(TRUTH_REVIEW), budgets=list(metrics.PRIMARY_BUDGETS),
        qualification=bind(qualification_path),
        scaled_fractions=list(metrics.SCALED_FRACTIONS),
        purpose='Repair the existing fixed-model density diagnostic after the common-recipe correction.',
        claim_scope='Descriptive development density diagnostic; no new training or selection threshold.',
        sealed_test_opened=False))
    def job(command, count=None):
        key = f'{KEY}-density-{count}-{command}-v1' if count else f'{KEY}-density-{command}-v1'
        expected = (BASE/str(count)/('summary.json' if command == 'score' else 'review.json')) if count else ROOT/'reports'/f'{KEY}-density-curve-v1.json'
        path = ROOT/'specs'/f'{key}.job.json'
        assert not path.exists()
        write(path, dict(id=key, argv=[str(REPO/'.venv/bin/python'), '-m',
            'experiments.ranking_zoom_20261021.common_density', command, *([str(count)] if count else [])],
            threads=2, memory_gib=4, seconds=1800, gpu=False, disk_gib=.05,
            expected_outputs=[str(expected)]))
        return path
    scores = [job('score', n) for n in reversed(COUNTS)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(lambda p: run_job(str(p)), scores))
    assert all(o['returncode'] == 0 for o in outcomes), outcomes
    for n in COUNTS:
        assert run_job(str(job('review', n)))['returncode'] == 0
    assert run_job(str(job('report')))['returncode'] == 0


if __name__ == '__main__':
    command = sys.argv[1]
    {'score': score, 'review': review, 'report': report, 'stage': stage}[command](
        *([int(sys.argv[2])] if len(sys.argv) > 2 else []))
