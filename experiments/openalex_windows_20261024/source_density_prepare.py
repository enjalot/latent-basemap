"""Estimate global-neighbor membership without reading evaluation truth."""
from .common import *
from .source_density_core import parameters,probabilities
import numpy as np
import sys
import time


def run(panel):
    start=time.monotonic();rp=ROOT/'registrations/round49-v1.json';reg=read(rp)
    if panel=='projection-8000000':assert read(ROOT/'registrations/round49-large-selection-v1.json')['launch_large']
    qualification=ROOT/'reports/round49-density-qualification-v1.json';q=read(qualification)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('source_density_core.py'))
    fp=ROOT/'fits'/reg['parents'][panel]/'fit.json';fit=read(fp)
    part=read(fit['partition']['path']);n=fit['reference_count'];total=n+4096
    outer=np.empty(total);dimension=np.empty(total);seen=np.zeros(total,bool);inputs=[]
    tri=np.tril_indices(15);diagonal=np.flatnonzero(tri[0]==tri[1]);assert len(diagonal)==15
    for role,offset,count in [(fit['reference_role'],0,n),('dev_queries',n,4096)]:
        for first in range(0,count,1000000):
            size=min(count-first,1000000)
            path=ROOT/'data/anchor-features'/f'{role}.{first:08d}-{size}.gram120.f32.json'
            f=read(path);assert f['status']=='complete' and f['role']==role and f['first']==first and f['rows']==size
            assert f['packed_triangle']=='numpy.tril_indices(15), diagonal included'
            assert bind(f['gram']['path'])==f['gram']
            gram=np.load(f['gram']['path'],mmap_mode='r')
            for startrow in range(0,size,32768):
                end=min(startrow+32768,size);rows=np.arange(offset+first+startrow,offset+first+end)
                outer[rows],dimension[rows]=parameters(gram[startrow:end,diagonal])
                seen[rows]=True
            inputs.append(bind(path))
    assert seen.all();seen[:]=False
    graph_path=Path(fit['local_graph']['path']);g=read(graph_path)
    assert bind(graph_path)==fit['local_graph'] and g['partition']==fit['partition']
    weights=np.empty((total,15),np.float32)
    for binding in g['files']:
        assert bind(binding['path'])==binding
        a=np.load(binding['path']);rows=a['rows'];assert not seen[rows].any();seen[rows]=True
        # Gram diagonal stores squared Euclidean distance; normalized cosine*d2.
        weights[rows]=probabilities(2*a['distances'][:,1:16],outer[rows],dimension[rows],n)
    assert seen.all()
    out=ROOT/'data/source-density'/reg['names'][panel];out.mkdir(parents=True)
    np.save(out/'source15_probability.f32.npy',weights)
    np.save(out/'dimension.f32.npy',dimension.astype(np.float32));np.save(out/'anchor_radius.f32.npy',outer.astype(np.float32))
    write(out/'complete.json',dict(status='complete',parent_fit=bind(fp),partition=fit['partition'],
        weights=bind(out/'source15_probability.f32.npy'),dimension=bind(out/'dimension.f32.npy'),
        anchor_radius=bind(out/'anchor_radius.f32.npy'),source_graph=bind(graph_path),anchor_features=inputs,
        formula='m=clip(14/sum(log(r15/rj)),2,128); lambda=15*(Nref/2M)*(r/r15)^m; probability=PoissonCDF(14;lambda).',
        caveat='Heuristic local-homogeneity and Poisson approximation; estimated probabilities are not exact global source15 membership. Clipping and zero-radius fallback are adaptations.',
        probability_mass_quantiles=np.quantile(weights.sum(axis=1),[0,.05,.5,.95,1]).tolist(),
        dimension_quantiles=np.quantile(dimension,[0,.05,.5,.95,1]).tolist(),zero_radius_rows=int((outer<1e-6).sum()),
        no_evaluation_truth_read=True,protected_roles_opened=False,qualification=bind(qualification),
        registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SOURCE DENSITY',panel,np.quantile(weights.sum(axis=1),[0,.5,1]),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
