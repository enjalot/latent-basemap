import numpy as np
import pytest
from local_placement_probe import mean_place, mode_place


@pytest.mark.parametrize('dimension',[2,3])
def test_mode_matches_scalar_oracle_and_is_batch_independent(dimension):
    rng=np.random.default_rng(42)
    coordinates=rng.normal(size=(80,dimension))
    nearest=np.stack([rng.choice(80,30,replace=False) for _ in range(5)])
    similarities=-np.sort(rng.uniform(0,.2,(5,30)),axis=1)
    h=.3
    actual=mode_place(similarities,nearest,coordinates,h)
    expected=[]
    for s,ids in zip(similarities,nearest):
        w=np.exp((s-s[0])/.05);w/=sum(w)
        y=coordinates[ids]
        density=[sum(w[j]*np.exp(-sum((y[j]-c)**2)/(2*h*h)) for j in range(len(y))) for c in y]
        c=y[np.argmax(density)]
        for _ in range(3):
            weights=np.array([w[j]*np.exp(-sum((y[j]-c)**2)/(2*h*h)) for j in range(len(y))])
            c=sum(weights[j]*y[j] for j in range(len(y)))/sum(weights)
        expected.append(c)
    np.testing.assert_allclose(actual,np.array(expected),atol=1e-6,rtol=0)
    np.testing.assert_array_equal(actual,np.concatenate([mode_place(s[None],n[None],coordinates,h) for s,n in zip(similarities,nearest)]))
    # Isotropic scale and translation preserve the placement geometry.
    moved=mode_place(similarities,nearest,coordinates*3+2,h*3)
    np.testing.assert_allclose(moved,actual*3+2,atol=1e-6,rtol=0)


def test_mean_is_constant_when_all_anchor_positions_equal():
    nearest=np.tile(np.arange(30),(4,1))
    scores=np.zeros((4,30))
    coordinates=np.full((30,3),.125)
    np.testing.assert_array_equal(mean_place(scores,nearest,coordinates),np.full((4,3),.125))
