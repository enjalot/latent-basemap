"""Locate frozen positive/negative training targets among all fitted map points.

Targets here are diagnostic IDs, not a replacement source-neighbor truth set.
The existing rank engine is reused only for strict/tie rank intervals.
"""
import json
from pathlib import Path
import time
import numpy as np
from .bootstrap import ROOT, sha, write
from experiments.benchmark_20261019 import metrics, map_rank_tree


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def run():
    start = time.monotonic()
    output = ROOT/'reports/frozen-training-triplet-ranks-v1.json'
    assert not output.exists()
    registry = ROOT/'reports/research-parent-registry-v1.json'
    entries = [e for e in json.loads(registry.read_text()) if e['training_rows'] == 524288]
    assert len(entries) == 3
    results = []
    for entry in entries:
        key = entry['key']; mp = ROOT/'triplets'/key/'receipt.json'
        mined = json.loads(mp.read_text())
        assert mined['status'] == 'complete' and mined['roles_opened'] == ['train']
        tr = mined['artifacts']['triplets']; assert sha(tr['path']) == tr['sha256']
        selected = np.load(tr['path'], allow_pickle=False)[:4096]
        assert selected.shape == (4096, 3) and len(np.unique(selected[:, 0])) == 4096
        fits = [('parent', Path(entry['parent_fit']), Path(entry['parent_review']))]
        fits += [(arm, ROOT/'research'/f'{key}-{arm}-v1'/'fit_receipt.json',
                  ROOT/'reports'/f'{key}-{arm}-v1-review.json') for arm in ('control', 'ranking')]
        for arm, fp, rp in fits:
            fit, review = [json.loads(p.read_text()) for p in (fp, rp)]
            assert fit['status'] == 'complete' and review['status'] == 'passed' and not review['failures']
            assert review['fit_receipt'] == bind(fp)
            assert fit['binding']['train_rows'] == 524288 and fit['binding']['dimension'] == 2
            assert fit['binding']['train_ids_sha256'] == mined['training_ids_sha256']
            rec = fit['inference_roles']['train']; cp = Path(rec['coordinates']['path'])
            assert sha(cp) == rec['coordinates']['sha256']
            assert sha(rec['ids_path']) == rec['ids_sha256'] == mined['training_ids_sha256']
            coords = np.load(cp, mmap_mode='r', allow_pickle=False)
            ids = np.load(rec['ids_path'], mmap_mode='r', allow_pickle=False)
            assert coords.dtype == np.float32 and coords.shape == (524288, 2)
            q, qi = coords[selected[:, 0]], ids[selected[:, 0]]
            targets = ids[selected[:, 1:]]
            # The rank routine's CSR contract uses a total weight k. Equal
            # dummy weights are only an adapter for two arbitrary target IDs;
            # no source-recall scorer is called with this structure.
            payload = dict(offsets=np.arange(4097, dtype=np.int64)*2, ids=targets.reshape(-1),
                weights=np.full(8192, .5), query_ids_sha256=metrics.array_sha256(np.asarray(qi, np.int64)),
                reference_ids_set_sha256=metrics.array_sha256(np.sort(np.asarray(ids, np.int64))))
            ranks = map_rank_tree.exact_map_rank_tree(q, coords, qi, ids, payload, k=1)
            strict = ranks['rank_strictly_closer'].reshape(4096, 2)
            ties = ranks['rank_tie_count'].reshape(4096, 2)
            assert (strict >= 0).all() and (ties >= 1).all()
            # Separate exhaustive ordered-FP64 witnesses for both targets.
            sample = np.sort(np.random.default_rng(20261022).choice(4096, 8, replace=False))
            for row in sample:
                distances = np.zeros(len(coords), dtype=np.float64)
                for col in range(2):
                    delta = np.asarray(coords[:, col], np.float64)-np.float64(q[row, col])
                    distances += delta*delta
                distances[selected[row, 0]] = np.inf
                for col, pos in enumerate(selected[row, 1:]):
                    assert (distances < distances[pos]).sum() == strict[row, col]
                    assert (distances == distances[pos]).sum() == ties[row, col]
            folder = ROOT/'triplet-diagnostics'/key/arm; folder.mkdir(parents=True, exist_ok=False)
            files = {}
            for name, array in [('target_ids_positive_negative', targets), ('rank_strictly_closer', strict), ('rank_tie_count', ties)]:
                p = folder/f'{name}.npy'; np.save(p, array, allow_pickle=False); files[name] = bind(p)
            results.append(dict(dataset=entry['dataset'], arm=arm, fit=bind(fp), fit_review=bind(rp),
                triplet_receipt=bind(mp), arrays=files, witness_rows=sample.tolist(),
                positive_best_rank_quantiles=np.quantile(strict[:, 0]+1, [0, .25, .5, .75, .95, 1]).tolist(),
                negative_best_rank_quantiles=np.quantile(strict[:, 1]+1, [0, .25, .5, .75, .95, 1]).tolist(),
                original_negative_definitely_among_nearest64_fraction=float((strict[:, 1]+ties[:, 1] <= 64).mean()),
                original_negative_possibly_among_nearest64_fraction=float((strict[:, 1] < 64).mean()),
                sampled_positive_membership={str(b): float(np.clip((b-strict[:, 0])/ties[:, 0], 0, 1).mean()) for b in (15, 250, 2000)}))
    write(output, dict(status='complete', schema='frozen-training-triplet-rank-diagnostic-v1',
        registry=bind(registry), training_rows=524288, triplets_per_condition=4096, results=results,
        elapsed_seconds=time.monotonic()-start, source_roles_opened=['train'],
        source_vectors_read=False, development_opened=False, sealed_test_opened=False,
        interpretation='Exploratory ranks of one frozen graph-positive and one source-verified false competitor per sampled training anchor. These targets are not full source-k15 truth and this is not a benchmark recall result. No refreshed mining or optimizer update is performed.'))
    print(json.dumps(dict(status='complete', models=len(results), seconds=time.monotonic()-start)))


if __name__ == '__main__':
    run()
