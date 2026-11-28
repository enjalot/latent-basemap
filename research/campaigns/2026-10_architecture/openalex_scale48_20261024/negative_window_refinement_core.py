"""Matched restarted layout refinement for window-locality/force-prior controls.

This calls the pinned UMAP embedding function unchanged. It restarts Adam from
saved coordinates, applies its normal recentering and epoch-dependent pruning,
and does not claim to resume the original optimizer state or recipe exposure.
"""
from .common import *
import copy
import inspect
import numpy as np
import sys


QUAL=ROOT/'reports/negative-window-refinement-core-qualification-v1.json'


def settings(n):
    absolute=min(200000,n);relative=max(200,int(.1*n));base=(absolute/n)**.75;fraction=(relative/n)**.75
    return dict(absolute_auto=dict(window=absolute,prior=None),
        fraction_auto=dict(window=relative,prior=None),
        fraction_absolute_prior=dict(window=relative,prior=base),
        absolute_fraction_prior=dict(window=absolute,prior=fraction),
        global_auto=dict(window=n,prior=None))


def fit(graph,coordinates,window,prior,epochs=50,seed=42):
    import umap.umap_ as u
    import numba
    numba.set_num_threads(4)
    assert graph.format=='csr' and graph.shape==(len(coordinates),len(coordinates))
    assert coordinates.dtype==np.float32 and coordinates.shape[1]==2 and np.isfinite(coordinates).all()
    assert epochs==50 and seed==42 and 200<=window<=len(coordinates)
    a,b=u.find_ab_params(1.,.1)
    return u.simplicial_set_embedding(data=None,graph=graph.copy(),n_components=2,initial_alpha=1.,a=a,b=b,
        gamma=1.,negative_sample_rate=5,n_epochs=epochs,init=coordinates.copy(),random_state=np.random.RandomState(seed),
        metric='cosine',metric_kwds={},densmap=False,densmap_kwds={},output_dens=False,
        euclidean_output=True,parallel=False,verbose=False,compatibility_layout=False,optimizer='adam',
        negative_selection_range=window,negative_sample_scale=prior,exclude_graph_neighbors=False,
        negative_sample_scale_adaptation_samples=128,good_initialization=False)[0]


def qualify():
    import umap
    import umap.umap_ as u
    import numba
    numba.set_num_threads(4)
    original=u.simplicial_set_embedding;captured=[]
    rng=np.random.default_rng(8123);data=rng.normal(size=(1536,6)).astype(np.float32)
    init=rng.normal(size=(1536,2)).astype(np.float32)
    def intercept(*args,**kwargs):
        bound=inspect.signature(original).bind(*args,**kwargs);bound.apply_defaults()
        values=bound.arguments;g=values['graph'].copy();x=values['init'].copy()
        assert values['negative_sample_rate']==5 and values['n_epochs']==50
        direct=dict(values,data=None,graph=g.copy(),init=x.copy(),random_state=copy.deepcopy(values['random_state']))
        # Both paths see exactly the same pre-pruning graph, arrays and RNG.
        output=original(*args,**kwargs);replay=original(**direct)
        np.testing.assert_array_equal(output[0],replay[0])
        # The small helper passes the same effective numerical settings; the
        # source metric is unused by array initialization without density terms.
        helper=fit(g,x,values['negative_selection_range'],values['negative_sample_scale'])
        np.testing.assert_array_equal(helper,output[0])
        captured.append(dict(rows=len(x),window=values['negative_selection_range'],prior=values['negative_sample_scale'],
            original_and_data_none_and_helper_bitwise=True,initial_graph_edges=g.nnz,
            retained_graph_edges=int(np.sum(g.data>=g.data.max()/50))))
        return output
    # Avoid recursive interception when testing the helper.
    def outer(*args,**kwargs):
        u.simplicial_set_embedding=original
        try:return intercept(*args,**kwargs)
        finally:u.simplicial_set_embedding=outer
    u.simplicial_set_embedding=outer
    try:
        for window,prior in [(384,None),(768,.25),(1536,None)]:
            model=umap.UMAP(n_components=2,n_neighbors=16,n_epochs=50,init=init.copy(),metric='cosine',
                min_dist=.1,spread=1.,random_state=42,transform_seed=42,n_jobs=1,
                negative_sample_rate=5,negative_selection_range=window,negative_sample_scale=prior)
            result=model.fit_transform(data)
            assert np.isfinite(result).all()
    finally:u.simplicial_set_embedding=original
    # At2M the fractional and absolute window/prior controls coincide exactly.
    s=settings(2000000);assert s['absolute_auto']==s['fraction_auto']
    assert s['fraction_absolute_prior']==s['absolute_fraction_prior']
    from scipy.sparse import csr_matrix
    n=1536;rows=np.repeat(np.arange(n),2);cols=np.column_stack(((np.arange(n)+1)%n,(np.arange(n)-1)%n)).ravel()
    g=csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(n,n))
    automatic=fit(g,init,384,None);explicit=fit(g,init,384,(384/n)**.75)
    np.testing.assert_array_equal(automatic,explicit)
    defaults=ROOT/'reports/benchmark-effective-defaults-latest.json';audit=read(read(defaults)['report']['path'])
    package=Path(u.__file__).parent
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),umap_version=umap.__version__,
        package_python_sources={str(p):sha(p) for p in sorted(package.rglob('*.py'))},
        actual_UMAP_fit_entrypoint_replays=captured,automatic_prior_equals_explicit_replay=True,
        two_million_factorial_aliases_identical=True,full_size_settings={str(n):settings(n) for n in [524288,2000000,4000000]},
        graph_and_initial_coordinates_not_mutated=True,source_vectors_not_needed_for_unique_array_initialization=True,
        frozen_default_audit=read(defaults)['report'],
        scope='50-epoch restarted refinement, including normal recentering and1/50 maximum-weight pruning. No carried optimizer moments, no spectral initialization and no claim of equivalence to another50epochs of the original200-epoch schedule. Controls share all changes.',
        completed_utc=now()))
    print('Negative-window refinement core qualified',len(captured),'actual-entrypoint replays')


if __name__=='__main__':{'qualify':qualify}[sys.argv[1]]()
