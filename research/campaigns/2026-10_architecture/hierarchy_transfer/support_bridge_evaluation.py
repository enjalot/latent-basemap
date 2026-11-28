"""Explain existing matched-dose contrasts by fixed source-support descriptors."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from wide_context_math import bound, artifact_bytes
from scaled_math import timing_gate
from support_bridge_math import edge_credit, grouped

NREF, NQ = 262144, 2048


def one(name, d, out):
    start = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    descriptor, dose, large, truth = (H/s/t for s, t in
        [('support-bridge-source-v1', name), ('dose-evaluation-v1', key), ('large-evaluation-v1', key), ('source-search-v1', name)])
    dr, er, lr, tr = [read(p/'complete.json') for p in [descriptor, dose, large, truth]]
    assert dr['truth_receipt_sha256'] == er['source_truth_receipt_sha256'] == sha(truth/'complete.json')
    assert er['larger_receipt_sha256'] == sha(large/'complete.json')
    ip, ids, mass = [bound(truth, f, tr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    intent = read(H/'dose-control-intent-v1.json')
    budgets = [15, 250, 2000, 16000]
    bysize, transitions, fullmass = {}, {}, {}
    for size in [65536, 262144]:
        root = descriptor/str(size)
        assert dr['support_receipts'][str(size)] == sha(root/'complete.json')
        r = read(root/'complete.json')
        expected = H/('source-search-v1' if size == 65536 else 'large-source-search-v1')/name
        assert r['source_receipt_sha256'] == sha(expected/'complete.json')
        if size == 262144:
            assert lr['source_receipt_sha256'] == r['source_receipt_sha256']
        bysize[size] = {'anchor': bound(root, 'category.u8.npy', r), 'radius': bound(root, 'radius-bin.u8.npy', r)}
    for axis, count in [('anchor', 4), ('radius', 5)]:
        transitions[axis] = bysize[65536][axis]*count+bysize[262144][axis]
        fullmass[axis] = bound(descriptor, f'{axis}-transition-mass.f64.npy', dr)
        np.testing.assert_allclose(grouped(np.ones(len(ids)), ip, mass, transitions[axis], count*count)[:, 0], fullmass[axis], atol=2e-13, rtol=0)
    cohorts_root = H/'cohorts-v1'/name
    cr = read(cohorts_root/'complete.json')
    assert cr['role_receipt_sha256'] == dr['role_receipt_sha256'] == er['role_receipt_sha256']
    assert sha(cohorts_root/'labels.json') == cr['files']['labels.json']
    cohort_labels = read(cohorts_root/'labels.json')
    base = H/'static-evaluation-v2'/key
    boundary = bound(base, 'query-boundary.bool.npy')
    assert er['boundary_sha256'] == sha(base/'query-boundary.bool.npy')
    cohort_labels['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    maps, credits, scores, pairs = {}, {}, {}, []
    for contrast in intent['primary_contrasts']:
        for label, root, r, size in [(contrast['candidate'], dose, er, 65536), (contrast['control'], large, lr, 262144)]:
            if label in credits:
                continue
            guard()
            points = bound(root, f'{label}-projected.f32.npy', r)
            scores[label] = bound(root, f'{label}-recall.f64.npy', r)
            assert points.shape == (NREF+NQ, d) and scores[label].shape == (NQ, 4)
            credit, witness = edge_credit(points[:NREF], points[NREF:], ip, ids, budgets, witnesses=16)
            reconstructed = grouped(credit, ip, mass, np.zeros(len(ids), np.uint8), 1)[:, :, 0]
            np.testing.assert_allclose(reconstructed, scores[label], atol=2e-13, rtol=0)
            np.save(folder/f'{label}-edge-credit.f64.npy', credit)
            axes = {}
            for axis, count in [('anchor', 4), ('radius', 5)]:
                values = grouped(credit, ip, mass, bysize[size][axis], count)
                np.testing.assert_allclose(values.sum(2), scores[label], atol=2e-13, rtol=0)
                np.save(folder/f'{label}-{axis}-retrieved-mass.f64.npy', values)
                axes[axis] = values.mean(0).tolist()
            maps[label] = {'training_rows': size, 'means': reconstructed.mean(0).tolist(), 'axes': axes,
                           'per_edge_witness': witness, 'saved_original_score_max_error': float(np.max(abs(reconstructed-scores[label]))),
                           'evaluation_receipt_sha256': sha(root/'complete.json')}
            credits[label] = credit
            write(folder/'progress.json', {'status': 'support_bridge_score_replay', 'utc': now(), 'maps_complete': len(maps), 'total': 6})
        a, b = contrast['candidate'], contrast['control']
        rawdelta = credits[a]-credits[b]
        delta = scores[a]-scores[b]
        existing = [c for c in er['contrasts'] if c['candidate'] == a and c['control'] == b]
        assert len(existing) == 4 and [c['budget'] for c in existing] == budgets
        np.testing.assert_allclose([c['delta'] for c in existing], delta.mean(0), atol=2e-13, rtol=0)
        axes = {}
        for axis, count in [('anchor', 4), ('radius', 5)]:
            labels = transitions[axis]
            gain = grouped(np.maximum(rawdelta, 0), ip, mass, labels, count*count)
            loss = grouped(np.maximum(-rawdelta, 0), ip, mass, labels, count*count)
            net = gain-loss
            np.testing.assert_allclose(net.sum(2), delta, atol=2e-13, rtol=0)
            for suffix, values in [('gain', gain), ('loss', loss), ('net', net)]:
                np.save(folder/f'{a}-minus-{b}-{axis}-{suffix}.f64.npy', values)
            groups = {}
            for group_axis, values in cohort_labels.items():
                values = np.asarray(values)
                results = {}
                for label in np.unique(values):
                    mask = values == label
                    results[str(label)] = {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40),
                                          'net_means': net[mask].mean(0).tolist()}
                groups[group_axis] = results
            axes[axis] = {'transition_truth_mass_means': fullmass[axis].mean(0).tolist(),
                          'gained_means': gain.mean(0).tolist(), 'lost_means': loss.mean(0).tolist(),
                          'net_means': net.mean(0).tolist(), 'cohorts_descriptive': groups,
                          'maximum_query_reconstruction_error': float(np.max(abs(net.sum(2)-delta)))}
        pairs.append({'candidate': a, 'control': b, 'original_overall_contrasts': existing,
                      'axes': axes, 'sign': 'small-support dose candidate minus larger-support control'})
    assert len(maps) == 6 and len(pairs) == 3
    r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': budgets,
         'maps': maps, 'pairs': pairs, 'seconds': time.monotonic()-start,
         'bindings': {str(p/'complete.json'): sha(p/'complete.json') for p in [descriptor, dose, large, truth, cohorts_root]},
         'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'new_inference': False,
         'scope': 'Descriptive exact decomposition of existing matched-rowepoch dose contrasts. Support categories are not necessary/sufficient recall conditions or causal model-architecture classifications.'}
    write(folder/'complete.json', r)
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': r['seconds']}


def run():
    start = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'support-bridge-intent-v1.json')
    write(out/'intent.json', intent)
    for stage in ['support-bridge-source-v1', 'dose-evaluation-v1', 'large-evaluation-v1']:
        t = read(H/stage/'terminal.json')
        assert t['status'] == 'complete' and t['summary_sha256'] == sha(H/stage/'summary.json')
    jobs = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = []
    for name, d in jobs:
        records.append(one(name, d, out))
        if len(records) == 1:
            remaining = sum(1 if dim == 2 else 2 for _, dim in jobs[1:])
            write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **timing_gate(records[0]['seconds'], remaining, 1, 7200)})
        assert artifact_bytes([out, H/'support-bridge-source-v1']) < intent['resources']['extra_artifact_cap_gib']*2**30
        write(out/'progress.json', {'status': 'support_bridge_decompositions', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
                              'cases': records, 'new_inference': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
