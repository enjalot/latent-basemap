"""Check CDF intervals and the importance-weighted gradient identity."""
from .common import *
from .importance_core import distribution
import numpy as np


def run():
    from .prepare import setup
    torch = setup()
    hits = np.array([0, 1, 3, 7, 11, 14, 15, 15], np.float64)
    records = []
    for scheme in ('uniformcdf', 'defectcdf'):
        cdf, probability = distribution(hits, scheme)
        weights = 1/(len(hits)*probability)
        gradient = np.array([-.2, 3., -7., 0., .0001, 1., 2., 4.])
        expected = gradient.mean()
        actual = np.sum(probability*weights*gradient)
        assert abs(actual-expected) < 1e-14
        positions = np.r_[0., np.nextafter(cdf[:-1], 0), cdf[:-1], np.nextafter(1., 0)]
        indices = np.searchsorted(cdf, positions, side='right')
        assert ((indices >= 0) & (indices < len(hits))).all()
        lower = np.r_[0., cdf[:-1]]
        assert ((positions >= lower[indices]) & (positions < cdf[indices])).all()
        device = torch.searchsorted(torch.tensor(cdf, device='cuda'), torch.tensor(positions, device='cuda'), right=True)
        np.testing.assert_array_equal(device.cpu(), indices)
        records.append(dict(scheme=scheme, expectation_error=abs(actual-expected),
            maximum_importance_weight=float(weights.max()), cdf_boundary_cpu_cuda_replayed=True))
    a,b = distribution(np.full(73,15), 'defectcdf')
    c,d = distribution(np.full(73,15), 'uniformcdf')
    np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    assert read(ROOT/'reports/round13-trust-qualification-v1.json')['status'] == 'passed'
    write(ROOT/'reports/round55-importance-qualification-v1.json', dict(status='passed', records=records,
        all_solved_uniform_fallback=True, core=bind(Path(__file__).with_name('importance_core.py')),
        source=bind(Path(__file__)), completed_utc=now()))
    print('IMPORTANCE SAMPLING QUALIFIED', records, flush=True)


if __name__ == '__main__':
    run()
