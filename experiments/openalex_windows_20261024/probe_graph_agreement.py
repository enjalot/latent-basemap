"""Measure the existing approximate training graph against exact nonself anchors."""
from .common import *
import numpy as np
from experiments.benchmark_20261019.review_development_reports import bootstrap


def run():
    rp = ROOT/'registrations/training-graph-agreement-v1.json'
    read(rp)
    data = read(ROOT/'data/training-probe/complete.json')
    assert data['status'] == 'complete'
    rows = np.load(data['query_positions']['path'])
    exact = np.load(data['anchors']['path'])
    ids = np.load(data['query_ids']['path'])
    manifest = read(ROOT/'data/scale2m/manifest.json')
    binding = manifest['source_graph']['indices']
    assert bind(binding['path']) == binding
    approximate = np.asarray(np.load(binding['path'], mmap_mode='r')[rows, :15])
    match = (approximate[:, :, None] == exact[:, None, :]).any(axis=2)
    recall = match.mean(axis=1)
    assert not (approximate == rows[:, None]).any()
    for row in (0, len(rows)//2, len(rows)-1):
        assert abs(recall[row]-len(set(approximate[row]) & set(exact[row]))/15) < 1e-15
    out = ROOT/'reports/training-graph-agreement-v1.json'
    write(out, dict(status='complete', graph=binding, exact_probe=bind(ROOT/'data/training-probe/complete.json'),
        queries=len(rows), mean_source15_agreement=float(recall.mean()), ci95=bootstrap(recall, ids).tolist(),
        quantiles=np.quantile(recall, [0, .05, .5, .95, 1]).tolist(),
        minimum_row_unique_neighbors=int(min(len(set(row)) for row in approximate)),
        scalar_set_intersection_replayed=True, source=bind(Path(__file__)), registration=bind(rp), completed_utc=now()))
    print('TRAINING GRAPH AGREEMENT', recall.mean(), flush=True)


if __name__ == '__main__':
    run()
