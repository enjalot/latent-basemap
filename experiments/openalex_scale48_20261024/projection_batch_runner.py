"""Run frozen public insertion with the qualified batch size and fresh witnesses."""
from .common import *
import importlib.util
import numpy as np
import time
import sys


def paths(original):
    p = Path(original)
    return p.with_name(p.stem+'.batch1024-v2.json'), p.with_name(p.stem+'.batch1024-v2-audit.json')


def run(original):
    start = time.monotonic(); sp = Path(original); spec = read(sp)
    qualp = ROOT/'reports/public-projection-batch1024-qualification-v1.json'; qual = read(qualp)
    assert qual['status'] == 'passed'
    for path, digest in qual['numerical_cores'].items():
        assert sha(path) == digest
    assert spec['projection_batch_size'] == 128 and spec['projection_threads'] == 4
    assert set(spec['projections']) == {'dev_queries', 'projection', 'ref_heldout'}
    fp = Path(spec['fit_receipt_path']); assert sha(fp) == spec['fit_receipt_sha256']
    fit = read(fp); assert fit['status'] == 'complete' and fit['training_size'] == 4000000
    b = fit['coordinates']['train']; assert sha(b['path']) == b['sha256']
    reference = np.array(np.load(b['path'], mmap_mode='r'), dtype=np.float32, order='C')
    assert reference.shape == (4000000, fit['parameters']['dimension'])
    rs = spec['projections']['dev_queries']
    nn = np.asarray(np.load(rs['nearest_indices'], mmap_mode='r')[:1024])
    cs = np.asarray(np.load(rs['cosine_similarities'], mmap_mode='r')[:1024])
    assert nn.shape == cs.shape == (1024, 15)
    search = read(rs['search_receipt_path']); assert search['status'] == 'complete'
    assert sha(rs['search_receipt_path']) == rs['search_receipt_sha256']
    artifacts = search['query_results']['dev_queries']['artifacts']
    for key in ['nearest_indices', 'cosine_similarities']:
        assert str(Path(rs[key]).resolve()) == artifacts[key]['path'] and sha(rs[key]) == artifacts[key]['sha256']
    epochs = int(rs.get('epochs', 100)); rate = int(rs.get('negative_sample_rate', fit['parameters']['negative_sample_rate']))
    seed = int(rs.get('seed', fit['parameters']['transform_seed']))
    assert epochs == 100 and rate in [5, 60] and seed == 42
    for p in spec['projections'].values():
        assert int(p.get('epochs', 100)) == epochs
        assert int(p.get('negative_sample_rate', fit['parameters']['negative_sample_rate'])) == rate
        assert int(p.get('seed', fit['parameters']['transform_seed'])) == seed
    sys.path.insert(0, str(REPO/'experiments/hierarchy'))
    from umap_frozen_transform import insert
    import numba
    numba.set_num_threads(4)
    def place(indices):
        value, result = insert(reference, nn[indices], cs[indices], epochs=epochs,
            negative_sample_rate=rate, seed=seed, query_parallel=True)
        assert result['fixed_reference_unchanged']
        return value
    baseline = np.concatenate([place(np.arange(i, i+128)) for i in range(0, 1024, 128)])
    candidate = place(np.arange(1024)); np.testing.assert_array_equal(candidate, baseline)
    np.testing.assert_array_equal(place(np.arange(1023, -1, -1))[::-1], baseline)
    for row in [0, 511, 1023]:
        np.testing.assert_array_equal(place(np.array([row]))[0], baseline[row])
    candidate_spec, audit = paths(sp)
    revised = dict(spec, projection_batch_size=1024)
    immutable(candidate_spec, revised)
    assert {k: v for k, v in revised.items() if k != 'projection_batch_size'} == {k: v for k, v in spec.items() if k != 'projection_batch_size'}
    immutable(audit, dict(status='passed', original_projection_spec=bind(sp), actual_projection_spec=bind(candidate_spec),
        generic_qualification=bind(qualp), fit=bind(fp), source_search=bind(rs['search_receipt_path']),
        first1024_queries_old_new_reversed_and_single_bitwise=True,
        output_sha256=hashlib.sha256(candidate.tobytes()).hexdigest(),
        full_reference_checks_remain_before_and_after_every_insert_call=True,
        epochs=epochs, negative_sample_rate=rate, seed=seed, old_batch=128, new_batch=1024,
        preflight_wall_seconds=time.monotonic()-start, source=bind(Path(__file__)), completed_utc=now()))
    del reference, candidate, baseline
    runner = REPO/'experiments/benchmark_20261019/projection_only.py'
    module_spec = importlib.util.spec_from_file_location('public_projection_only_original', runner)
    module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
    result = module.run(str(candidate_spec))
    print(json.dumps(dict(status=result['status'], batch_admission=bind(audit),
        full_wrapper_wall_seconds=time.monotonic()-start, original_runner_reported_seconds=result.get('elapsed_seconds'))), flush=True)
    if result['status'] != 'complete':
        raise RuntimeError(result.get('error', 'Projection failed'))


if __name__ == '__main__':
    run(sys.argv[1])
