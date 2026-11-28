"""Descriptive contraction of fixed-k radii across nested reference counts."""
import numpy as np


def contraction(counts, radii):
    counts = np.asarray(counts, np.float64)
    radii = np.asarray(radii, np.float64)
    assert counts.ndim == 1 and len(counts) >= 3 and np.all(np.diff(counts) > 0)
    assert radii.ndim == 2 and radii.shape[1] == len(counts)
    assert np.isfinite(radii).all() and (radii > 0).all()
    x = np.log(counts); y = np.log(radii); centered = x-x.mean()
    alpha = -(y @ centered)/(centered @ centered)
    adjacent = -np.diff(y, axis=1)/np.diff(x)
    fitted = y.mean(axis=1, keepdims=True)-alpha[:, None]*centered
    rmse = np.sqrt(np.mean((y-fitted)**2, axis=1))
    return np.column_stack([alpha, adjacent, y, rmse])


def columns(counts, arms):
    counts = list(counts)
    tail = ['alpha_ols']+[f'alpha_{a}_{b}' for a,b in zip(counts[:-1], counts[1:])]
    tail += [f'log_radius_{n}' for n in counts]+['log_radius_ols_rmse']
    names = [f'{arm}.{name}' for arm in ['source', *arms] for name in tail]
    names += [f'{arms[1]}_minus_{arms[0]}.{name}' for name in tail[:len(counts)]]
    names += [f'{arm}_minus_source.alpha_ols' for arm in arms]
    return names


def measurements(counts, cosine_cutoff, normalized_map_radius, floor, arms):
    source = np.asarray(cosine_cutoff, np.float64)
    mapped = np.asarray(normalized_map_radius, np.float64)
    assert source.ndim == 2 and source.shape[1] == len(counts)
    assert mapped.shape == (2, *source.shape)
    assert np.isfinite(source).all() and np.isfinite(mapped).all() and (mapped >= 0).all()
    assert (source >= -1e-6).all() and (source <= 2+1e-6).all()
    valid_source = (source > floor).all(axis=1)
    valid_map = (mapped > 0).all(axis=(0,2))
    mask = valid_source & valid_map
    source_radius = np.sqrt(2*np.maximum(source, 0))
    names = columns(counts, arms)
    values = np.full((len(source), len(names)), np.nan)
    if mask.any():
        blocks = [contraction(counts, source_radius[mask])]
        blocks += [contraction(counts, value[mask]) for value in mapped]
        delta = blocks[2][:,:len(counts)]-blocks[1][:,:len(counts)]
        source_delta = np.column_stack([b[:,0]-blocks[0][:,0] for b in blocks[1:]])
        values[mask] = np.column_stack([*blocks, delta, source_delta])
    return dict(values=values, columns=names, mask=mask,
        source_excluded=int((~valid_source).sum()), map_zero_excluded=int((~valid_map).sum()),
        joint_excluded=int((~mask).sum()))


def qualify():
    from .common import ROOT, Path, bind, immutable, now
    counts = np.array([1,2,4,8])*1000000
    exponents = np.array([.5,.25,-.2,0])
    radii = np.array([1.,2.,3.,4.])[:,None]*(counts/counts[0])[None,:]**(-exponents[:,None])
    result = contraction(counts,radii)
    np.testing.assert_allclose(result[:,0],exponents,atol=1e-14)
    np.testing.assert_allclose(result[:,1:4],np.repeat(exponents[:,None],3,axis=1),atol=1e-14)
    np.testing.assert_allclose(result[:,-1],0,atol=1e-14)
    scaled = contraction(counts,17*radii)
    np.testing.assert_allclose(scaled[:,:4],result[:,:4],atol=1e-14)
    np.testing.assert_allclose(scaled[:,4:8]-result[:,4:8],np.log(17),atol=1e-14)
    rng = np.random.default_rng(42); irregular = rng.uniform(.01,3,(9,4))
    measured = contraction(counts,irregular)
    oracle = np.array([-np.polyfit(np.log(counts),np.log(row),1)[0] for row in irregular])
    np.testing.assert_allclose(measured[:,0],oracle,atol=1e-13)
    cutoff = np.tile([.02,.01,.005,.002],(4,1)); cutoff[1,-1]=0; cutoff[2,-1]=.0005
    mapped = np.tile(np.array([.1,.07,.05,.035]),(2,4,1)); mapped[0,3,1]=0
    a = measurements(counts,cutoff,mapped,.001,['cold','occupancy'])
    np.testing.assert_array_equal(a['mask'],[True,False,False,False])
    assert a['source_excluded']==2 and a['map_zero_excluded']==1 and a['joint_excluded']==3
    assert np.isnan(a['values'][1:]).all()
    np.testing.assert_array_equal(a['values'][0,-6:],np.r_[np.zeros(4),a['values'][0,9]-a['values'][0,0],a['values'][0,18]-a['values'][0,0]])
    replay=measurements(counts,cutoff[::-1],mapped[:,::-1],.001,['cold','occupancy'])
    np.testing.assert_array_equal(a['values'],replay['values'][::-1])
    all_zero=measurements(counts,np.zeros((4,4)),mapped,.001,['cold','occupancy'])
    assert not all_zero['mask'].any() and np.isnan(all_zero['values']).all()
    output=ROOT/'reports/neighbor-radius-core-qualification-v1.json'
    immutable(output,dict(status='passed',core=bind(Path(__file__)),
        checks=['exact power laws including negative and zero exponents','constant rescaling invariance',
                'independent polynomial regression oracle','source threshold and map-zero common masks',
                'paired arm differences','reversed query order','empty eligible population'],
        protected_roles_opened=False,completed_utc=now()))
    print('Radius contraction core qualified')


if __name__=='__main__': qualify()
