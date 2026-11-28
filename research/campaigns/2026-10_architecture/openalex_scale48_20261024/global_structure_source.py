"""Small public source samples shared by every map of a reference universe."""
from .common import *
from .public_source import Source
from .global_structure_core import sample_pairs, squared_distances, MARGINS
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import time
import sys

REG = ROOT/'registrations/global-structure-v1.json'
BASE = ROOT/'data/global-structure'


def output(dataset, role, n):
    return BASE/dataset/f'{role}-prefix{n}'/'complete.json'


def stage():
    qualification = ROOT/'reports/global-structure-core-qualification-v1.json'
    assert read(qualification)['status'] == 'passed'
    assert read(qualification)['source'] == bind(Path(__file__).with_name('global_structure_core.py'))
    immutable(REG, dict(status='registered', query_count=256, pairs_per_query=128,
        query_seed=2026102408, pair_seed=2026102409, margin_thresholds=list(MARGINS),
        sample='Uniform256 of4096 public development query positions, shared across universes. For each query,128 ordered uniform pairs of distinct reference positions; draw again only when both positions coincide. Query/reference identity disjointness is mandatory.',
        source_metric='Squared Euclidean distances after the established FP32 source row normalization and unchanged FP64 promotion. Explicit sequential FP64 component differences and sums; no GEMM cancellation.',
        map_metric='Explicit sequential FP64 squared Euclidean distance in2D or3D. A map-distance tie receives half credit for a strict source ordering. Exact source-distance ties are undefined and excluded, with counts retained.',
        outputs=['mean per-query triplet agreement', 'source-margin sensitivity', 'source-gap-weighted triplet agreement',
                 'per-query sampled distance Spearman', 'pooled sampled distance Spearman', 'tie and eligibility counts'],
        margins='Require abs(d1_squared-d2_squared)/(d1_squared+d2_squared) greater than0,1e-4,1e-3,1e-2. No numerical near-tie is silently turned into a tie.',
        uncertainty='2000 identity-family bootstrap resamples of the256 selected queries,seed20261024,conditional on fixed reference pairs. No claim of optimizer, reference-sampling or adaptive-selection uncertainty. Undefined queries/draws remain explicit.',
        scaling='Whole-reference sampling at every declared universe. Nested OpenAlex projection maps additionally score the same first1M source triplets, to isolate coordinate changes from changing sampled points. These are separate views.',
        historical_difference='The old basemap.eval triplet metric sampled within one point population and used equality of signs, so map ties earned zero for strict source order. This fresh query/reference,half-tie diagnostic is not numerically interchangeable with those older scores.',
        literature=dict(title='Understanding How Dimension Reduction Tools Work',
            url='https://jmlr.org/papers/volume22/20-1061/20-1061.pdf',
            connection='Random Triplet Accuracy for global relative distance ordering; source margins, half map-tie credit and independent query/reference populations are explicit local adaptations.'),
        interpretation='Restore a broad-geometry diagnostic alongside local retrieval and density. No combined quality score or advancement gate. Uniform triplets emphasize broad source-distance ordering and may be insensitive to very local errors.',
        qualification=bind(qualification), metric_core=bind(Path(__file__).with_name('global_structure_core.py')),
        source_core=bind(Path(__file__)), historical_core=bind(REPO/'basemap/eval.py'), registered_utc=now()))
    datasets = sorted(r['dataset'] for r in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions'])
    conditions = [(ds, role, n) for ds in datasets for role, n in [('ref_heldout', 1000000), ('train_4m', 4000000)]]
    conditions += [('openalex-denseon', 'proj_8m', n) for n in [1000000, 2000000, 4000000, 8000000]]
    for ds, role, n in conditions:
        identifier = f'global-structure-source-{ds}-{role}-{n}'
        job(identifier, [PYTHON, '-m', MODULE+'.global_structure_source', 'source', ds, role, n],
            seconds=300, threads=2, memory=6, disk=.003, outputs=[output(ds, role, n)],
            dependencies=[REG, qualification], priority=90)
        validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('GLOBAL STRUCTURE SOURCES STAGED', len(conditions), flush=True)


def run(dataset, role, count):
    start = time.monotonic(); n = int(count); reg = read(REG)
    assert reg['source_core'] == bind(Path(__file__))
    assert reg['metric_core'] == bind(Path(__file__).with_name('global_structure_core.py'))
    assert role in ['ref_heldout', 'train_4m', 'proj_8m']
    if role == 'proj_8m':
        assert dataset == 'openalex-denseon' and n in [1000000, 2000000, 4000000, 8000000]
    else:
        assert n == (1000000 if role == 'ref_heldout' else 4000000)
    source = Source(dataset); ids = np.asarray(source.arrays(role)[1][:n], np.int64)
    assert len(ids) == n
    qids = np.asarray(source.arrays('dev_queries')[1], np.int64); assert len(qids) == 4096
    assert np.intersect1d(qids, ids).size == 0
    selected = np.sort(np.random.default_rng(reg['query_seed']).choice(len(qids), reg['query_count'], replace=False))
    pairs = sample_pairs(n, len(selected), reg['pairs_per_query'], reg['pair_seed'])
    qx = source.vectors('dev_queries', selected, normalize=True).astype(np.float64)
    distance = np.empty(pairs.shape, np.float64)
    for i in range(len(selected)):
        x = source.vectors(role, pairs[i].ravel(), normalize=True).astype(np.float64)
        source.store.release()
        distance[i] = squared_distances(qx[i], x).reshape(-1, 2)
        if i in [0, len(selected)//2, len(selected)-1]:
            qr = source.vectors('dev_queries', selected[i:i+1], normalize=True)[0].astype(np.float64)
            np.testing.assert_array_equal(qr, qx[i])
            xr = source.vectors(role, pairs[i].ravel()[::-1], normalize=True).astype(np.float64)
            source.store.release()
            np.testing.assert_array_equal(squared_distances(qr, xr)[::-1], distance[i].ravel())
    out = output(dataset, role, n); out.parent.mkdir(parents=True, exist_ok=True); assert not out.exists()
    arrays = {}
    for key, value in [('query_positions', selected), ('reference_pairs', pairs), ('source_squared_distances', distance)]:
        path = out.parent/(key+'.npy'); np.save(path, value); arrays[key] = bind(path)
    md = read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][dataset]
    assert md['manifest'] == source.record['role_manifest']
    assert bind(md['groups']['path']) == md['groups'] and bind(md['query_ids']['path']) == md['query_ids']
    np.testing.assert_array_equal(np.load(md['query_ids']['path']), qids)
    source.close()
    write(out, dict(status='complete', dataset=dataset, reference_role=role, reference_count=n,
        role_manifest=source.record['role_manifest'], arrays=arrays,
        full_query_ids_sha256=array_sha256(qids), selected_query_ids_sha256=array_sha256(qids[selected]),
        reference_ids_set_sha256=array_sha256(np.sort(ids)), metadata=md, query_count=len(selected),
        pairs_per_query=reg['pairs_per_query'], full_source_request_replay_witnesses=[0, len(selected)//2, len(selected)-1],
        source_reads_bounded_to_sampled_rows=True, protected_roles_opened=False,
        registration=bind(REG), source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('GLOBAL SOURCE COMPLETE', dataset, role, n, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'stage':
        stage()
    else:
        assert sys.argv[1] == 'source'
        run(*sys.argv[2:])
