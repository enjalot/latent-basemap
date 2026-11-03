"""Posthoc transfer of the frozen-parent ordering task to public unseen roles."""
import json
from pathlib import Path
import sys
import time
import numpy as np

from .bootstrap import ROOT, sha, write
from .compare_ranking import parent_panels, reviewed_panels, bound_array
from .evidence import old_arrays
from experiments.benchmark_20261019 import metrics


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def arrays_for(summary, record, names):
    if 'score_array_files' in record:
        return {n: bound_array(record['score_array_files'][n]) for n in names}
    return old_arrays(record, Path(record['summary']['path']), names=names)


def coordinates(fp, summary):
    fit = json.loads(Path(fp).read_text())
    assert fit['status'] == 'complete'
    values = {}
    for role in ('dev_queries', 'ref_heldout'):
        rec = fit['inference_roles'][role]
        assert sha(rec['coordinates']['path']) == rec['coordinates']['sha256']
        assert sha(rec['ids_path']) == rec['ids_sha256']
        ids = np.load(rec['ids_path'], allow_pickle=False)
        coords = np.load(rec['coordinates']['path'], mmap_mode='r', allow_pickle=False)
        assert coords.dtype == np.float32 and coords.shape == (len(ids), 2)
        values[role] = ids, coords
    qi, q = values['dev_queries']; ri, refs = values['ref_heldout']
    ci = summary['comparison_identity']
    assert ci['query_role'] == 'dev_queries' and len(qi) == 4096 and len(ri) == 1000000
    assert metrics.array_sha256(np.asarray(qi, np.int64)) == ci['query_ids_sha256']
    assert metrics.array_sha256(np.sort(np.asarray(ri, np.int64))) == ci['reference_ids_set_sha256']
    return qi, q, ri, refs


def run(key):
    started = time.monotonic()
    reg = ROOT/'reports/research-parent-registry-v1.json'
    entry = next(e for e in json.loads(reg.read_text()) if e['key'] == key)
    output = ROOT/'reports'/f'{key}-dev-triplet-transfer-v1.json'
    assert not output.exists()
    parent, parent_review = parent_panels(entry['dataset'], entry['training_rows'], entry['parent_fit'])
    panel = ('dev_queries', 'ref_heldout_1000000')
    summary, _, record = parent[panel]
    names = ('top15_source_distance_excess', 'map_top15_reference_ids', 'truth_ids', 'truth_offsets', 'truth_weights')
    original = arrays_for(summary, record, names)
    cutoff_path = Path(summary['truth_dir'])/'source-cutoff.f32.npy'
    assert sha(cutoff_path) == summary['identity']['truth_artifact_sha256'][str(cutoff_path)]
    cutoff = np.load(cutoff_path, allow_pickle=False)
    qi, _, ri, _ = coordinates(entry['parent_fit'], summary)
    # Persisted excess is max(source_distance - source_k15_radius, 0).
    threshold = .25*cutoff.astype(np.float64)+.0001
    acceptable = original['top15_source_distance_excess'] > threshold[:, None]
    selected = np.flatnonzero(acceptable.any(axis=1))
    assert len(selected), 'No source-far parent top15 competitors; report requires a nonempty diagnostic subset.'
    negative_slot = acceptable.argmax(axis=1)[selected]
    negative_ids = original['map_top15_reference_ids'][selected, negative_slot]
    rng = np.random.default_rng(2026102103)
    positives = []
    for row in selected:
        lo, hi = original['truth_offsets'][row:row+2]
        ids, weights = original['truth_ids'][lo:hi], original['truth_weights'][lo:hi]
        assert np.isclose(weights.sum(), 15)
        positives.append(rng.choice(ids, p=weights/weights.sum()))
        assert negative_ids[len(positives)-1] not in ids
    targets = np.column_stack((positives, negative_ids)).astype(np.int64)
    order = np.argsort(ri, kind='stable'); positions = order[np.searchsorted(ri[order], targets)]
    np.testing.assert_array_equal(ri[positions], targets)
    folder = ROOT/'dev-triplet-diagnostics'/key; folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, value in [('selected_query_rows', selected), ('positive_negative_stable_ids', targets),
                        ('negative_source_distance_excess', original['top15_source_distance_excess'][selected, negative_slot]),
                        ('source_k15_radius', cutoff[selected])]:
        p = folder/f'{name}.npy'; np.save(p, value, allow_pickle=False); files[name] = bind(p)
    arms = [('parent', entry['parent_fit'], parent, parent_review)]
    for arm in ('control', 'ranking'):
        panels, review = reviewed_panels(f'{key}-{arm}-v1')
        arms.append((arm, str(ROOT/'research'/f'{key}-{arm}-v1'/'fit_receipt.json'), panels, review))
    results = []
    import torch
    from .ranking import relative_ranking_loss
    torch.set_num_threads(2)
    for arm, fp, panels, review in arms:
        s, arrays, rec = panels[panel]
        aq, q, ar, refs = coordinates(fp, s)
        np.testing.assert_array_equal(aq, qi); np.testing.assert_array_equal(ar, ri)
        assert s['comparison_identity']['truth_identity_sha256'] == summary['comparison_identity']['truth_identity_sha256']
        z = np.stack((q[selected], refs[positions[:, 0]], refs[positions[:, 1]]), axis=1)
        a, p, n = [np.asarray(z[:, col], np.float64) for col in range(3)]
        dp, dn = np.square(a-p).sum(1), np.square(a-n).sum(1)
        with torch.no_grad():
            t = torch.from_numpy(z.copy())
            loss = float(relative_ranking_loss(t[:, 0], t[:, 1], t[:, 2]))
        assert np.isfinite(loss)
        if 'recall' not in arrays or 'budget_labels' not in arrays:
            arrays = arrays_for(s, rec, ('recall', 'budget_labels'))
        budgets = arrays['budget_labels'].tolist()
        results.append(dict(arm=arm, fit=bind(Path(fp)), score_review=review,
            relative_ranking_loss=loss, positive_strictly_closer_fraction=float((dp < dn).mean()),
            positive_negative_tie_fraction=float((dp == dn).mean()),
            subset_full_source_k15_recall={b: float(arrays['recall'][selected, budgets.index(b)].mean()) for b in ('B15', 'B250', 'B2000')}))
    write(output, dict(status='complete', schema='public-dev-triplet-transfer-diagnostic-v1',
        dataset=entry['dataset'], training_rows=entry['training_rows'], parent_evidence=parent_review,
        query_role='dev_queries', reference_role='ref_heldout', selected_queries=len(selected),
        selection_fraction=len(selected)/4096, arrays=files, results=results,
        selection='First source-far competitor among frozen parent map top15; one true positive sampled by source-truth weight, seed2026102103. Selection uses no candidate coordinates.',
        differences_from_training='Only top15 parent map competitors are available here, versus 64 in training mining; positives use exact unseen-reference truth, versus the training graph. This is a conditional diagnostic subset.',
        interpretation='Posthoc development diagnostic of the same relative-order surrogate on wholly unseen query/reference roles; no fresh confirmation or change to registered criteria. 512K remains numerical qualification only.',
        elapsed_seconds=time.monotonic()-started, new_source_vectors_read=False, sealed_test_opened=False,
        optimizer_steps=0))
    print(json.dumps(dict(status='complete', key=key, queries=len(selected), seconds=time.monotonic()-started)))


if __name__ == '__main__':
    run(sys.argv[1])
