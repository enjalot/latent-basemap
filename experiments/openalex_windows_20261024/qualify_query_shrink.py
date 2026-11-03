"""Independent scalar and request-order witnesses for displacement shrinkage."""
from .common import *
from .query_shrink_core import shrink, project_ball
import numpy as np


def run():
    rng = np.random.default_rng(20261024)
    a = rng.uniform(-.8,.8,(71,3));b = rng.uniform(-.9,.9,(71,3))
    radii = rng.uniform(0,.2,len(a));radii[0] = 0
    for alpha in (.125,.25,.5):
        value = shrink(a,b,alpha)
        assert ((value >= np.minimum(a,b)) & (value <= np.maximum(a,b))).all()
        np.testing.assert_array_equal(shrink(a[::-1],b[::-1],alpha),value[::-1])
        for row in range(len(a)):
            np.testing.assert_array_equal(shrink(a[row:row+1],b[row:row+1],alpha)[0],value[row])
    value = project_ball(b,a,radii)
    assert (np.linalg.norm(value-a,axis=1) <= radii+1e-15).all()
    np.testing.assert_array_equal(project_ball(b[::-1],a[::-1],radii[::-1]),value[::-1])
    for row in range(len(a)):
        delta = b[row]-a[row];length = float(sum(float(x)*float(x) for x in delta))**.5
        expected = a[row]+min(1.,float(radii[row])/max(length,1e-300))*delta
        np.testing.assert_allclose(value[row],expected,rtol=0,atol=3e-16)
        np.testing.assert_array_equal(project_ball(b[row:row+1],a[row:row+1],radii[row:row+1])[0],value[row])
    write(ROOT/'reports/round57-shrink-qualification-v1.json',dict(status='passed',
        convex_combination_bounds=True,ball_projection_scalar_replayed=True,
        zero_radius_replayed=True,individual_and_permuted_requests_bitwise=True,
        core=bind(Path(__file__).with_name('query_shrink_core.py')),source=bind(Path(__file__)),completed_utc=now()))
    print('QUERY SHRINKAGE QUALIFIED',flush=True)


if __name__ == '__main__':
    run()
