"""CUDA/component witnesses before any full region-purity producer is admitted."""
from .common import *
from .public_source import Source
from .region_purity_source import nearest, setup
from .region_purity_core import BoundaryAccumulator, roundoff_bound, squared_distances, agreement
import numpy as np


def run():
    torch = setup()
    rng = np.random.default_rng(912)
    source = Source('openalex-denseon')
    rows = np.sort(rng.choice(524288, 4096, replace=False))
    x = source.vectors('train_512k', rows, normalize=True).astype(np.float64)
    query = source.vectors('dev_queries', np.arange(17), normalize=True).astype(np.float64)
    centers = x[:256].copy()
    centers[1] = centers[0]
    labels, ambiguous = nearest(torch, x, centers)
    for i in np.r_[0, 1, np.linspace(0, len(x)-1, 31, dtype=int)]:
        assert labels[i] == np.argmin(squared_distances(x[i], centers))
    chunked = np.concatenate([nearest(torch, x[i:i+257], centers)[0] for i in range(0, len(x), 257)])
    np.testing.assert_array_equal(labels, chunked)
    labels = np.c_[labels, labels % 31]
    qlabels = np.c_[nearest(torch, query, centers)[0], nearest(torch, query, centers)[0] % 31]
    xt = torch.as_tensor(x, device='cuda')
    qt = torch.as_tensor(query, device='cuda')
    approximate = ((qt*qt).sum(1)[:, None]+(xt*xt).sum(1)[None, :]-2*qt@xt.T).clamp_min(0).cpu().numpy()
    tolerance = roundoff_bound(x.shape[1], 2.)
    maximum = 0.
    for i in range(len(query)):
        direct = squared_distances(query[i], x)
        maximum = max(maximum, float(abs(direct-approximate[i]).max()))
        requests = [4, 15, 250, 2000]
        oracle = agreement(direct, labels, qlabels[i], requests)
        for j, k in enumerate(requests):
            a = BoundaryAccumulator(np.partition(approximate[i], k-1)[k-1], tolerance, k, qlabels[i])
            for begin in range(0, len(x), 197):
                a.add(approximate[i, begin:begin+197], labels[begin:begin+197], x[begin:begin+197], query[i])
            np.testing.assert_allclose(a.finish()[0], oracle[j], rtol=0, atol=2e-15)
    assert maximum < tolerance
    source.close()
    write(ROOT/'reports/region-purity-cuda-qualification-v1.json', dict(status='passed',
        real_public_rows=len(x), independent_public_queries=len(query), protected_roles_opened=False,
        full_component_labels_and_neighborhoods_passed=True, cuda_chunk_labels_bitwise=True,
        duplicate_centroid_ties_component_resolved=ambiguous,
        maximum_fp64_gram_vs_component_distance_error=maximum, conservative_bound=tolerance,
        source_core=bind(Path(__file__).with_name('region_purity_source.py')),
        metric_core=bind(Path(__file__).with_name('region_purity_core.py')),
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    run()
