"""Scalar Poisson recurrence and source-distance unit fixtures."""
from .common import *
from .source_density_core import parameters,probabilities
import numpy as np
from scipy.special import gammaincc
import math


def run():
    rates=np.array([0,.1,1,5,15,30,100.])
    exact=np.array([math.exp(-x)*sum(x**j/math.factorial(j) for j in range(15)) for x in rates])
    np.testing.assert_allclose(gammaincc(15,rates),exact,rtol=1e-13,atol=1e-15)
    rng=np.random.default_rng(49);anchors=rng.normal(size=(7,15,5));queries=rng.normal(size=(7,5))
    shifted=anchors-queries[:,None];gram=shifted@np.swapaxes(shifted,1,2)
    tri=np.tril_indices(15);packed=gram[:,tri[0],tri[1]];diag=packed[:,tri[0]==tri[1]]
    np.testing.assert_allclose(diag,(shifted**2).sum(axis=2),rtol=1e-14,atol=1e-14)
    outer,dimension=parameters(diag)
    direct=[]
    for row in diag:
        r=sorted(math.sqrt(max(float(v),0)) for v in row)
        direct.append(min(128,max(2,14/max(sum(math.log(max(r[-1],1e-6)/max(v,1e-6)) for v in r[:-1]),1e-12))))
    np.testing.assert_allclose(dimension,direct,rtol=1e-13,atol=1e-13)
    distances=np.tile(np.linspace(.0001,100,15),(7,1))
    first=probabilities(distances,outer,dimension,1000000);large=probabilities(distances,outer,dimension,8000000)
    assert (np.diff(first,axis=1)<=0).all() and (large<=first).all()
    np.testing.assert_allclose(first,probabilities(distances*9,outer*3,dimension,1000000),rtol=0,atol=1e-6)
    zero=probabilities(np.array([[0.,1.]]),np.array([0.]),np.array([128.]),1000000)
    np.testing.assert_array_equal(zero,[[1.,0.]])
    write(ROOT/'reports/round49-density-qualification-v1.json',dict(status='passed',poisson_scalar_recurrence=True,
        gram_diagonal_squared_units=True,scalar_dimension_replay=True,monotone_distance_and_population=True,
        source_scale_invariance=True,zero_radius_fallback=True,core=bind(Path(__file__).with_name('source_density_core.py')),
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
