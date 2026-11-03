"""Separate actual2M teacher quality from query reinsertion on a fitted-node probe."""
from .common import *
import numpy as np
import sys
import time


def prepare():
    from .prepare import setup
    torch = setup()
    start = time.monotonic()
    rp = ROOT/'registrations/training-support-probe-pushforward-v1.json'
    reg = read(rp)
    manifest = read(ROOT/'data/scale2m/manifest.json')
    gather = read(manifest['gather_receipt']['path'])
    xb = gather['output']
    assert sha(xb['path']) == xb['sha256']
    raw = np.load(xb['path'], mmap_mode='r')
    from experiments.tile_zoom_round2_20261022.sources import Source
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth, array_sha256
    source = Source('openalex-denseon')
    ri = np.asarray(source.arrays('train_2m')[1], np.int64)
    selection = np.sort(np.random.default_rng(reg['seed']).choice(2000000, reg['queries'], replace=False))
    witnesses = np.linspace(0, 1999999, 128, dtype=np.int64)
    np.testing.assert_array_equal(np.asarray(raw[witnesses], np.float32), source.vectors('train_2m', witnesses))
    qi = ri[selection]
    q = np.asarray(raw[selection], np.float32)
    truth = build_truth_gpu(q, raw, qi, ri, 'cosine', k=15, query_batch=128,
        reference_chunk_rows=131072, max_resident_reference_bytes=0,
        audit_query_count=4, global_audit_query_count=4)
    assert truth['cuda_receipt']['global_scalar_witnesses']['passed']
    assert (truth['eligible_counts'] == 1999999).all()
    truth.update(schema='openalex-training-support-probe-v1', query_count=len(qi), reference_count=len(ri),
        query_role='fitted_train2m_uniform_sample', reference_panel='fitted_train2m_self_excluded',
        source_gather=manifest['gather_receipt'], role_manifest=manifest['role_manifest'],
        query_selection_seed=reg['seed'], diagnostic_only=True, heldout_confirmation=False,
        protected_roles_opened=False, runner_source=bind(Path(__file__)))
    out = ROOT/'data/training-probe'
    out.mkdir()
    save_truth(truth, out/'truth')
    np.save(out/'query_positions.i64.npy', selection)
    np.save(out/'query_ids.i64.npy', qi)
    source.close()
    # Match the established exact normalized-source anchor protocol, excluding self.
    from experiments.tile_zoom_round2_20261022.anchors import ExactAnchors
    a = ExactAnchors('openalex-denseon')
    inverse = np.empty(2000000, np.int64)
    inverse[a.order] = np.arange(2000000)
    def search(rows, full_sort=False):
        padded = rows[np.minimum(np.arange(256), len(rows)-1)]
        with torch.inference_mode():
            sim = torch.from_numpy(a.xview[padded]).cuda()@a.tx.T
            sim[torch.arange(256, device='cuda'), torch.from_numpy(inverse[padded]).cuda()] = -torch.inf
            chosen, values = a.choose(sim)
            if full_sort:
                full = sim[:min(3, len(rows))].sort(dim=1, descending=True, stable=True)
                np.testing.assert_array_equal(chosen[:len(full.indices)].cpu(), full.indices[:, :15].cpu())
        return a.order[chosen[:len(rows)].cpu().numpy()].astype(np.int32)
    anchors = np.empty((len(selection), 15), np.int32)
    for first in range(0, len(selection), 256):
        selected = selection[first:first+256]
        anchors[first:first+len(selected)] = search(selected, full_sort=first == 0)
    assert not (anchors == selection[:, None]).any()
    witness = np.unique([0, len(selection)//2, len(selection)-1])
    np.testing.assert_array_equal(search(selection[witness]), anchors[witness])
    np.testing.assert_array_equal(search(selection[witness[::-1]]), anchors[witness[::-1]])
    for row in witness:
        np.testing.assert_array_equal(search(selection[row:row+1])[0], anchors[row])
    np.save(out/'anchors15.i32.npy', anchors)
    write(out/'complete.json', dict(status='complete', truth=bind(out/'truth/truth.json'),
        query_positions=bind(out/'query_positions.i64.npy'), query_ids=bind(out/'query_ids.i64.npy'),
        anchors=bind(out/'anchors15.i32.npy'), source_training_gather=manifest['gather_receipt'],
        reference_ids_set_sha256=array_sha256(np.sort(ri)), queries=len(selection), references=len(ri),
        self_excluded_from_truth_and_anchors=True, anchor_single_and_permuted_requests_bitwise=True,
        full_stable_sort_anchor_witness=True, source_scalar_witnesses_passed=True,
        mode='Fitted-node diagnostic; all sampled queries participated in teacher fitting. Only their explicit anchor identity is excluded during reinsertion.',
        source=bind(Path(__file__)), registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    a.source.close()
    print('TRAINING PROBE READY', time.monotonic()-start, flush=True)


def run(name):
    from .scale_place_v2 import context, anchor_mean
    from .gpu_rank_v2 import exact_map_rank
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.review_development_reports import bootstrap
    from experiments.tile_zoom_round2_20261022.score import load_ids
    start = time.monotonic()
    rp = ROOT/'registrations/training-support-probe-pushforward-v1.json'
    reg = read(rp)
    assert name in reg['teachers']
    prep = ROOT/'data/training-probe/complete.json'
    data = read(prep)
    assert data['status'] == 'complete' and data['source_scalar_witnesses_passed']
    bound = {}
    for key in ('query_positions', 'query_ids', 'anchors'):
        b = data[key]
        assert bind(b['path']) == b
        bound[key] = np.load(b['path'])
    selection, qi, anchors = bound['query_positions'], bound['query_ids'], bound['anchors']
    ri = np.asarray(load_ids('openalex-denseon', 'train_2m'), np.int64)
    np.testing.assert_array_equal(ri[selection], qi)
    tp = Path(data['truth']['path']).parent
    assert bind(tp/'truth.json') == data['truth']
    metadata, arrays = _load_truth_panel(tp)
    truth = dict(metadata, offsets=arrays['offsets'], ids=arrays['ids'], weights=arrays['weights'])
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    qualification = read(ROOT/'reports/gpu-rank-qualification-v2.json')
    assert qualification['status'] == 'passed'
    assert bind(Path(__file__).with_name('gpu_rank_v2.py')) == qualification['core']
    points = {'fitted': np.asarray(tc[selection], np.float64)}
    for k in (1, 15):
        points[f'mean{k}'] = anchor_mean(base[selection], anchors, tc, owner, geo, k)[0]
    out = ROOT/'reports/training-probe'/name
    out.mkdir(parents=True)
    records, recalls = {}, {}
    for method, query in points.items():
        ranks = exact_map_rank(query, tc, qi, ri, truth)
        result = metrics.score_exact(query, tc, qi, ri, truth, budgets=(15, 250, 2000), k=15, rank_result=ranks)
        assert (result['full_reference_count_after_self_exclusion'] == 1999999).all()
        for row in (0, len(qi)//2, len(qi)-1):
            distance = metrics._map_distance(query[row], tc)
            distance[ri == qi[row]] = np.inf
            order = np.argsort(ri, kind='stable')
            lo, hi = truth['offsets'][row:row+2]
            positions = order[np.searchsorted(ri[order], truth['ids'][lo:hi])]
            for j, pos in enumerate(positions):
                assert int((distance < distance[pos]).sum()) == result['rank_strictly_closer'][lo+j]
                assert int((distance == distance[pos]).sum()) == result['rank_tie_count'][lo+j]
        folder = out/method
        folder.mkdir()
        saved = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                path = folder/f'{key}.npy'
                np.save(path, value)
                saved[key] = bind(path)
        recalls[method] = result['recall']
        records[method] = dict(arrays=saved, global_recall=result['recall'].mean(axis=0).tolist(),
            ci95=[bootstrap(result['recall'][:, j], qi).tolist() for j in range(3)],
            backend_receipt=ranks['cuda_receipt'], full_reference_scalar_witnesses=[0, len(qi)//2, len(qi)-1])
    for method in ('mean1', 'mean15'):
        difference = recalls[method]-recalls['fitted']
        records[method]['versus_fitted'] = dict(difference=difference.mean(axis=0).tolist(),
            ci95=[bootstrap(difference[:, j], qi).tolist() for j in range(3)])
    write(out/'summary.json', dict(status='complete', teacher=name, fit=bind(fp), preparation=bind(prep),
        records=records, mode=data['mode'], query_count=len(qi), reference_count=len(ri),
        bootstrap='2000 draws over sampled unique stable IDs; not a fresh-query or independent-family confirmation',
        self_exclusion_exact=True, source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('TRAINING PROBE', name, {k: v['global_recall'] for k, v in records.items()}, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        run(sys.argv[1])
